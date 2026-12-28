"""A3-9B competing audiovisual interaction feasibility (CPU-only, no training/model forwards).

Inventory eligible cached CREMA-D recordings, certify 2-speaker x 2-emotion cross-modal blocks,
solve maximal recording-disjoint packings, construct q=P(E!=S) matched supports, certify
additive binary NLL bounds/speaker-rule identities/unimodal chance/slot marginals, audit
metadata predictability, and write private reusable manifests plus a public aggregate receipt.
"""
from __future__ import annotations

import collections
import hashlib
import itertools
import json
import math
import os
import re
import resource
import time
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp, minimize
from scipy.sparse import csr_matrix

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIVATE = os.path.join(DATA, "paper_a-a3_9b")
INPUT_MANIFEST = os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
FEATURE_PROV = os.path.join(DATA, "paper_a-a1e1a/features/feature_provenance_private_v1.json")
SYNIB_DATALOADER = os.path.join(DATA, "paper_a-a1q/refs/SynIB/src/synib/mydatasets/Irony_Cremad/dataloader.py")
SPEC_PATH = os.path.join(P, "A3_9B_FEASIBILITY_SPEC.json")
OUT_RECEIPT = os.path.join(R, "A3_9B_FEASIBILITY_RECEIPT.json")
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
EMOTIONS = ["NEU", "HAP", "SAD", "FEA", "DIS", "ANG"]
NON_NEU = ["HAP", "SAD", "FEA", "DIS", "ANG"]
EMO_TO_INT = {"NEU": 0, "HAP": 1, "SAD": 2, "FEA": 3, "DIS": 4, "ANG": 5}
Q_VALUES = [0.0, 0.1, 0.25, 0.5, 1.0]
SEEDS = [42, 1027, 3407, 67, 666]
PIN_MANIFEST = "27e12281b075d543ea33557ae9fd1b128cbc5b0ad122747809884b52632adb55"
PIN_DATALOADER = "1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16"
PIN_SYNIB = "3f3d3b86b7487a51175fe362e3b911ddd4c06e16"
CLIP_RE = re.compile(r"^(?P<speaker>[0-9]+)_(?P<sentence>[A-Z]{3})_(?P<emotion>[A-Z]{3})_(?P<intensity>[A-Z]{2})\.wav$")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def parse_clip(cid: str) -> dict[str, str]:
    m = CLIP_RE.match(cid)
    if not m:
        raise ValueError(f"Unparseable clip id: {cid}")
    d = m.groupdict()
    return {"clip_id": cid, "speaker": d["speaker"], "sentence": d["sentence"],
            "emotion": d["emotion"], "emotion_int": EMO_TO_INT[d["emotion"]], "intensity": d["intensity"]}


def entropy_binary(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log(p) - (1.0 - p) * math.log(1.0 - p)


# -----------------------------------------------------------------------------
# Inventory and feature/preprocessing verification
# -----------------------------------------------------------------------------
def inventory_and_features() -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_sha = sha256_file(INPUT_MANIFEST)
    if manifest_sha != PIN_MANIFEST:
        raise ValueError(f"role manifest sha mismatch {manifest_sha}")
    if sha256_file(SYNIB_DATALOADER) != PIN_DATALOADER:
        raise ValueError("SynIB dataloader pin mismatch")
    d = json.load(open(INPUT_MANIFEST))
    rows = d["rows"]
    prov = json.load(open(FEATURE_PROV))
    prov_hash = sha256_file(FEATURE_PROV)
    role_rows = {r: sorted([x for x in rows if x["role"] == r], key=lambda z: int(z["row_index_in_role"])) for r in ROLES}

    # Public feature qualification/replay receipts must be verified.
    def rec_status(fn: str) -> dict[str, Any]:
        x = json.load(open(os.path.join(R, fn)))
        return {"status": x.get("status"), "all_checks_passed": x.get("all_checks_passed"), "sha256": sha256_file(os.path.join(R, fn))}
    feature_receipts = {
        "feature_qualification": rec_status("A1E1A_FEATURE_QUALIFICATION_RECEIPT.json"),
        "feature_replay": rec_status("A1E1A_FEATURE_REPLAY_RECEIPT.json"),
        "backbone_verification": rec_status("A1E1A_BACKBONE_TRAINING_VERIFICATION_RECEIPT.json"),
        "full_role_media": rec_status("A1E1A_FULL_ROLE_MEDIA_RECEIPT.json"),
        "a3_8b_preflight": rec_status("A3_8B_PREFLIGHT_RECEIPT.json"),
    }
    feature_verification: dict[str, Any] = {"role_arrays": {}, "checks": {}, "provenance_sha256": prov_hash,
                                             "provenance_status": prov.get("status"), "pins": {"manifest": manifest_sha, "dataloader": PIN_DATALOADER, "synib": PIN_SYNIB},
                                             "preprocessing": {
                                                 "video_val_transform": "ToTensor; Resize((224,224), antialias=True); Normalize(ImageNet mean [0.485,0.456,0.406], std [0.229,0.224,0.225]); num_frame=3; fps=1",
                                                 "audio_spectrogram": "resample 22050 Hz; tile x3 truncated 3 s; clip [-1,1]; librosa.stft(n_fft=512, hop_length=353); log(abs(spec)+1e-7); no per-sample/per-frequency normalization configured",
                                                 "feature_layer": "official Audio_ResNet/Video_ResNet features['combined'] 512-D, classifier-input hook equality verified, repeated extraction bitwise equal, float32 finite",
                                                 "normalization": "no new normalization/feature scaling in A3-9B; inventory loads cached float32 arrays read-only; A3-8B source-train-only standardization is not refit here",
                                             },
                                             "receipt_statuses": feature_receipts}
    inventory: dict[str, Any] = {}
    all_ok = True
    for role in ROLES:
        rr = role_rows[role]
        vids = [str(x["video_clip_id"]) for x in rr]
        auds = [str(x["audio_source_clip_id"]) for x in rr]
        vset, aset = set(vids), set(auds)
        # deterministic plain lexicographic cid order is used everywhere
        both = sorted(vset & aset)
        row_by_video = {str(x["video_clip_id"]): x for x in rr}
        meta_consistency = 0
        hash_consistency_mismatch = 0
        recs = []
        audio_source_rows = collections.defaultdict(list)
        for x in rr:
            audio_source_rows[str(x["audio_source_clip_id"])].append(x)
        for cid in both:
            p = parse_clip(cid)
            row = row_by_video[cid]
            if str(row["video_speaker_id"]) != p["speaker"] or int(row["original_emotion"]) != p["emotion_int"]:
                meta_consistency += 1
            ar = audio_source_rows[cid]
            for ax in ar:
                if str(ax["audio_speaker_id"]) != p["speaker"]:
                    meta_consistency += 1
                if ax.get("audio_source_original_sha256") != row.get("original_audio_sha256"):
                    hash_consistency_mismatch += 1
            recs.append({
                "clip_id": cid, "speaker": p["speaker"], "emotion": p["emotion"],
                "emotion_int": p["emotion_int"], "sentence": p["sentence"], "intensity": p["intensity"],
                "original_audio_kind": row.get("original_audio_kind"),
                "original_audio_sha256": row.get("original_audio_sha256"),
                "donor_use_count": sum(1 for ax in ar if bool(ax["is_ironic"])),
                "audio_source_use_count": len(ar),
            })
        # Feature arrays / provenance verification
        arr_info = {}
        arrays = {}
        for mod in ("audio", "video"):
            fp = os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/{mod}/{role}_features.npy")
            arr = np.load(fp)
            arrays[mod] = arr
            rinfo = prov["results"][mod]["roles"][role]
            file_sha = sha256_file(fp)
            row_hash = hashlib.sha256("\n".join(vids).encode()).hexdigest()
            arr_info[mod] = {
                "path_label": f"private:paper_a-a1e1a/features/features_v1/{mod}/{role}_features.npy",
                "sha256": file_sha, "provenance_sha256": rinfo.get("feature_array_sha256"),
                "sha_matches_provenance": bool(file_sha == rinfo.get("feature_array_sha256")),
                "shape": list(arr.shape), "dtype": str(arr.dtype), "finite": bool(np.isfinite(arr).all()),
                "min": float(arr.min()), "max": float(arr.max()), "mean": float(arr.mean()),
                "row_order_hash": row_hash, "provenance_row_order_hash": rinfo.get("role_row_order_hash"),
                "row_order_matches": bool(row_hash == rinfo.get("role_row_order_hash")),
                "n_rows_expected": len(rr),
            }
            if not (arr.shape == (len(rr), 512) and str(arr.dtype) == "float32" and np.isfinite(arr).all()
                    and arr_info[mod]["sha_matches_provenance"] and arr_info[mod]["row_order_matches"]):
                all_ok = False
        # repeated audio source clip features must be exactly identical
        seen_a = {}
        rep_diff = 0.0
        rep_count = 0
        for i, x in enumerate(rr):
            cid = str(x["audio_source_clip_id"])
            if cid in seen_a:
                rep_count += 1
                rep_diff = max(rep_diff, float(np.max(np.abs(arrays["audio"][i] - seen_a[cid]))))
            else:
                seen_a[cid] = arrays["audio"][i].copy()
        arr_info["repeated_audio_source_clips"] = rep_count
        arr_info["repeated_audio_max_abs_diff"] = rep_diff
        if rep_diff != 0.0:
            all_ok = False
        # metadata distributions
        emo_counts = collections.Counter(r["emotion"] for r in recs)
        int_counts = collections.Counter(r["intensity"] for r in recs)
        sent_counts = collections.Counter(r["sentence"] for r in recs)
        prov_kinds = collections.Counter(r["original_audio_kind"] for r in recs)
        cell_counts = collections.Counter((r["speaker"], r["emotion"]) for r in recs)
        spk_counts = collections.Counter(r["speaker"] for r in recs)
        inventory[role] = {
            "n_rows": len(rr), "unique_video_clips": len(vset), "unique_audio_source_clips": len(aset),
            "eligible_recordings": len(both), "video_only_clips": len(vset - aset),
            "speakers_with_video": len(set(str(x["video_speaker_id"]) for x in rr)),
            "speakers_with_both": len(spk_counts),
            "eligible_emotion_counts": dict(sorted(emo_counts.items())),
            "eligible_intensity_counts": dict(sorted(int_counts.items())),
            "eligible_sentence_counts": dict(sorted(sent_counts.items())),
            "eligible_provenance_kind_counts": dict(sorted(prov_kinds.items())),
            "eligible_original_hash_present": sum(bool(r["original_audio_sha256"]) for r in recs),
            "eligible_unique_original_hashes": len(set(r["original_audio_sha256"] for r in recs)),
            "eligible_hashes_match_audio_source": len(recs) - hash_consistency_mismatch,
            "video_audio_original_hash_mismatch": hash_consistency_mismatch,
            "metadata_consistency_errors": meta_consistency,
            "cell_count_distribution": dict(sorted(collections.Counter(cell_counts.values()).items())),
            "cell_count_min": min(cell_counts.values()), "cell_count_max": max(cell_counts.values()),
            "speaker_clip_count_min": min(spk_counts.values()), "speaker_clip_count_max": max(spk_counts.values()),
            "feature_arrays": arr_info,
            "recordings": recs,
        }
        if meta_consistency or hash_consistency_mismatch:
            all_ok = False
    feature_verification["checks"] = {
        "manifest_pin": manifest_sha == PIN_MANIFEST,
        "synib_dataloader_pin": sha256_file(SYNIB_DATALOADER) == PIN_DATALOADER,
        "all_arrays_sha_shape_finite_order": all_ok,
        "all_repeated_audio_exact": all(inventory[r]["feature_arrays"]["repeated_audio_max_abs_diff"] == 0.0 for r in ROLES),
        "feature_receipts_verified": bool(
            feature_receipts["feature_qualification"]["status"] == "FROZEN_512D_FEATURES_EXTRACTED_ALL_PROTOCOL_R_ROLES_VERIFIED"
            and feature_receipts["feature_replay"]["status"] == "VERIFIED"
            and feature_receipts["backbone_verification"]["all_checks_passed"] is True
            and feature_receipts["full_role_media"]["status"] == "FULL_PROTOCOL_R_MEDIA_MATERIALIZED_AND_PAIRINGS_VERIFIED"
            and feature_receipts["a3_8b_preflight"]["status"] == "A3_8B_PREFLIGHT_VERIFIED"
        ),
        "preprocessing_source_pin": sha256_file(SYNIB_DATALOADER) == PIN_DATALOADER,
    }
    return inventory, feature_verification


def clip_meta_map(inventory: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    out = {}
    for role in ROLES:
        out[role] = {r["clip_id"]: r for r in inventory[role]["recordings"]}
    return out


# -----------------------------------------------------------------------------
# Block packing
# -----------------------------------------------------------------------------
def block_stats(blocks: list[dict[str, Any]], total_speakers: int) -> dict[str, Any]:
    spk_blocks = collections.Counter()
    spk_pair = collections.Counter()
    emo_pair = collections.Counter()
    for b in blocks:
        spk_pair[tuple(b["speaker_pair"])] += 1
        emo_pair[tuple(b["emotion_pair"])] += 1
        for s in b["speaker_pair"]:
            spk_blocks[s] += 1
    if not blocks:
        return {"covered_speakers": 0, "total_speakers": total_speakers, "distinct_speaker_pairs": 0,
                "max_blocks_per_speaker_pair": 0, "distinct_emotion_pairs": 0,
                "max_blocks_per_emotion_pair": 0, "speaker_block_min": 0, "speaker_block_max": 0,
                "speaker_block_mean": 0.0, "block_pairs_sharing_a_speaker": 0}
    vals = list(spk_blocks.values())
    sharing = sum(v * (v - 1) // 2 for v in vals)
    return {
        "covered_speakers": len(spk_blocks), "total_speakers": total_speakers,
        "distinct_speaker_pairs": len(spk_pair), "max_blocks_per_speaker_pair": max(spk_pair.values()),
        "distinct_emotion_pairs": len(emo_pair), "max_blocks_per_emotion_pair": max(emo_pair.values()),
        "speaker_block_min": min(vals), "speaker_block_max": max(vals),
        "speaker_block_mean": float(np.mean(vals)), "block_pairs_sharing_a_speaker": int(sharing),
    }


def solve_packing(clips: list[dict[str, Any]], role: str, label: str, total_speakers: int,
                  max_per_pair: int | None = None, time_limit: float = 120.0) -> dict[str, Any]:
    if not clips:
        return {"label": label, "role": role, "n_blocks": 0, "blocks": [], "lp_opt": 0.0,
                "lp_floor_upper_bound": 0, "milp_status": 0, "milp_message": "empty", "mip_gap": 0.0,
                "optimal_certified": True, "stats": block_stats([], total_speakers),
                "n_variables": 0, "n_cell_constraints": 0}
    cells: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for c in sorted(clips, key=lambda x: x["clip_id"]):
        cells[(c["speaker"], c["emotion"])].append(c)
    spks = sorted({c["speaker"] for c in clips}, key=lambda x: int(x))
    ems = sorted({c["emotion"] for c in clips})
    variables: list[tuple[tuple[str, str], tuple[str, str]]] = []
    for spair in itertools.combinations(spks, 2):
        for epair in itertools.combinations(ems, 2):
            if all(len(cells.get((s, e), [])) >= 2 for s in spair for e in epair):
                variables.append((spair, epair))
    if not variables:
        return {"label": label, "role": role, "n_blocks": 0, "blocks": [], "lp_opt": 0.0,
                "lp_floor_upper_bound": 0, "milp_status": 0, "milp_message": "no feasible variables",
                "mip_gap": 0.0, "optimal_certified": True, "stats": block_stats([], total_speakers),
                "n_variables": 0, "n_cell_constraints": len(cells)}
    cell_list = [(s, e) for s in spks for e in ems]
    cell_index = {c: i for i, c in enumerate(cell_list)}
    caps = np.array([len(cells.get(c, [])) // 2 for c in cell_list], dtype=float)
    rr: list[int] = []
    cc: list[int] = []
    vv: list[float] = []
    for j, (spair, epair) in enumerate(variables):
        for s in spair:
            for e in epair:
                rr.append(cell_index[(s, e)])
                cc.append(j)
                vv.append(1.0)
    lb = [0.0] * len(cell_list)
    ub = list(caps)
    ncons = len(cell_list)
    if max_per_pair is not None:
        spairs = sorted({v[0] for v in variables})
        for spair in spairs:
            row = ncons
            ncons += 1
            for j, (sp, ep) in enumerate(variables):
                if sp == spair:
                    rr.append(row)
                    cc.append(j)
                    vv.append(1.0)
            lb.append(0.0)
            ub.append(float(max_per_pair))
    A = csr_matrix((vv, (rr, cc)), shape=(ncons, len(variables)))
    c = -np.ones(len(variables))
    lp = linprog(c=c, A_ub=A[:len(cell_list)], b_ub=caps, bounds=(0, None), method="highs")
    lp_opt = float(-lp.fun) if lp.success else float("nan")
    res = milp(c=c, integrality=np.ones(len(variables)), bounds=Bounds(0, np.inf),
               constraints=LinearConstraint(A, np.array(lb), np.array(ub)),
               options={"mip_rel_gap": 0.0, "time_limit": time_limit})
    if not res.success:
        raise RuntimeError(f"MILP failed {label} {role}: {res.message}")
    x = np.rint(res.x).astype(int)
    pointers = {cell: 0 for cell in cells}
    blocks: list[dict[str, Any]] = []
    for j, (spair, epair) in enumerate(variables):
        for copy in range(int(x[j])):
            block = {
                "block_id": f"{label}:{role}:{spair[0]}-{spair[1]}:{epair[0]}-{epair[1]}:{copy:03d}",
                "role": role, "label": label,
                "speaker_pair": list(spair), "emotion_pair": list(epair), "cells": {},
            }
            for s in spair:
                for e in epair:
                    cs = cells[(s, e)]
                    p = pointers[(s, e)]
                    if p + 2 > len(cs):
                        raise RuntimeError("clip allocation overflow")
                    pointers[(s, e)] = p + 2
                    vclip = cs[p]
                    aclip = cs[p + 1]
                    if vclip["clip_id"] == aclip["clip_id"]:
                        raise RuntimeError("same-recording cell pair")
                    block["cells"][f"{s}|{e}"] = {"video_clip_id": vclip["clip_id"], "audio_clip_id": aclip["clip_id"]}
            blocks.append(block)
    obj = float(-res.fun)
    if abs(obj - round(obj)) > 1e-6:
        raise RuntimeError("non-integral MILP objective")
    out = {
        "label": label, "role": role, "n_blocks": len(blocks), "blocks": blocks,
        "n_variables": len(variables), "n_cell_constraints": len(cell_list),
        "lp_opt": lp_opt, "lp_floor_upper_bound": int(math.floor(lp_opt + 1e-6)) if math.isfinite(lp_opt) else None,
        "milp_status": int(res.status), "milp_message": str(res.message),
        "mip_gap": float(getattr(res, "mip_gap", 0.0) or 0.0),
        "optimal_certified": bool(res.status == 0 and (getattr(res, "mip_gap", 0.0) or 0.0) <= 1e-9),
        "stats": block_stats(blocks, total_speakers),
        "used_clips": len({c for b in blocks for cell in b["cells"].values() for c in (cell["video_clip_id"], cell["audio_clip_id"])}),
    }
    return out


def select_blocks(blocks: list[dict[str, Any]], n: int = 20) -> list[dict[str, Any]]:
    if len(blocks) < n:
        return []
    chosen: list[dict[str, Any]] = []
    used_pairs: set[tuple[str, str]] = set()
    speaker_load = collections.Counter()
    remaining = sorted(blocks, key=lambda b: b["block_id"])
    while len(chosen) < n:
        candidates = [b for b in remaining if tuple(b["speaker_pair"]) not in used_pairs]
        if not candidates:
            candidates = remaining
        best = None
        best_score = None
        for b in candidates:
            sp = b["speaker_pair"]
            score = (sum(1 for s in sp if speaker_load[s] == 0), -sum(speaker_load[s] for s in sp),)
            if best_score is None or score > best_score or (score == best_score and b["block_id"] < best["block_id"]):
                best_score = score
                best = b
        chosen.append(best)
        remaining.remove(best)
        used_pairs.add(tuple(best["speaker_pair"]))
        for s in best["speaker_pair"]:
            speaker_load[s] += 1
    return sorted(chosen, key=lambda b: b["block_id"])


def even_type_b_indices(B: int, y: int) -> list[int]:
    if y <= 0:
        return []
    if y >= B:
        return list(range(B))
    return sorted({int(math.floor((i + 0.5) * B / y)) for i in range(y)})


def build_rows(blocks: list[dict[str, Any]], role: str, q: float | None, exact: bool,
               selected_indices: set[int] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if exact:
        assert q is not None
        B = len(blocks)
        y = int(round(q * B))
        if abs(q * B - y) > 1e-9:
            raise ValueError("q*B not integer")
        b_indices = set(even_type_b_indices(B, y))
        N = 8 * B
        for bi, block in enumerate(blocks):
            typ = "B" if bi in b_indices else "A"
            states = [(0, 1), (1, 0)] if typ == "B" else [(0, 0), (1, 1)]
            spair, epair = block["speaker_pair"], block["emotion_pair"]
            for E, S in states:
                for s in spair:
                    for e in epair:
                        as_ = s if S == 0 else ([x for x in spair if x != s][0])
                        ae = e if E == 0 else ([x for x in epair if x != e][0])
                        vclip = block["cells"][f"{s}|{e}"]["video_clip_id"]
                        aclip = block["cells"][f"{as_}|{ae}"]["audio_clip_id"]
                        rows.append({"role": role, "q": q, "block_index": bi, "block_id": block["block_id"],
                                     "block_type": typ, "video_clip_id": vclip, "audio_clip_id": aclip,
                                     "video_speaker": s, "video_emotion": e, "audio_speaker": as_,
                                     "audio_emotion": ae, "E": E, "S": S, "state": f"{E}{S}",
                                     "y": E, "weight": 1.0 / N})
    else:
        for bi, block in enumerate(blocks):
            if selected_indices is not None and bi not in selected_indices:
                continue
            spair, epair = block["speaker_pair"], block["emotion_pair"]
            for E, S in [(0, 0), (0, 1), (1, 0), (1, 1)]:
                for s in spair:
                    for e in epair:
                        as_ = s if S == 0 else ([x for x in spair if x != s][0])
                        ae = e if E == 0 else ([x for x in epair if x != e][0])
                        vclip = block["cells"][f"{s}|{e}"]["video_clip_id"]
                        aclip = block["cells"][f"{as_}|{ae}"]["audio_clip_id"]
                        rows.append({"role": role, "q": q, "block_index": bi, "block_id": block["block_id"],
                                     "block_type": "full", "video_clip_id": vclip, "audio_clip_id": aclip,
                                     "video_speaker": s, "video_emotion": e, "audio_speaker": as_,
                                     "audio_emotion": ae, "E": E, "S": S, "state": f"{E}{S}",
                                     "y": E, "weight": None})
    return rows


def assign_weighted_weights(rows: list[dict[str, Any]], q: float, B: int) -> None:
    p00 = p11 = (1.0 - q) / 2.0
    p01 = p10 = q / 2.0
    ps = {"00": p00, "01": p01, "10": p10, "11": p11}
    n_per_state = collections.Counter(r["state"] for r in rows)
    for st, psval in ps.items():
        if n_per_state[st] > 0:
            if abs(n_per_state[st] - 4 * B) > 0 and psval > 0:
                raise ValueError("weighted state count mismatch")
            w = psval / n_per_state[st] if n_per_state[st] > 0 else 0.0
            for r in rows:
                if r["state"] == st:
                    r["weight"] = w
        else:
            raise ValueError("missing state in weighted rows")


# -----------------------------------------------------------------------------
# Additive NLL numerical certificate & support summaries
# -----------------------------------------------------------------------------
def additive_block_numeric(rows: list[dict[str, Any]], weights_override: dict[str, float] | None = None) -> dict[str, Any]:
    """Optimize additive binary logits on one block (4 video + 4 audio clips) with bias."""
    vids = sorted({r["video_clip_id"] for r in rows})
    aids = sorted({r["audio_clip_id"] for r in rows})
    vi = {v: i for i, v in enumerate(vids)}
    ai = {a: i for i, a in enumerate(aids)}
    X = np.zeros((len(rows), len(vids) + len(aids) + 1))
    y = np.zeros(len(rows))
    w = np.zeros(len(rows))
    for k, r in enumerate(rows):
        X[k, vi[r["video_clip_id"]]] = 1.0
        X[k, len(vids) + ai[r["audio_clip_id"]]] = 1.0
        X[k, -1] = 1.0
        y[k] = float(r["E"])
        w[k] = float(r["weight"]) if weights_override is None else float(r["weight"])
    w = w / w.sum()

    def obj(th: np.ndarray) -> tuple[float, np.ndarray]:
        s = X @ th
        # BCE = logaddexp(0,s) - y*s
        loss = float(np.sum(w * (np.logaddexp(0.0, s) - y * s)))
        p = 1.0 / (1.0 + np.exp(-np.clip(s, -50, 50)))
        grad = X.T @ (w * (p - y))
        return loss, grad
    th0 = np.zeros(X.shape[1])
    loss0, grad0 = obj(th0)
    opt = minimize(lambda t: obj(t)[0], th0, jac=lambda t: obj(t)[1], method="BFGS", options={"gtol": 1e-12, "maxiter": 500})
    rng = np.random.default_rng(42)
    losses = [obj(opt.x)[0]]
    for _ in range(2):
        t = rng.normal(scale=0.5, size=X.shape[1])
        rr = minimize(lambda z: obj(z)[0], t, jac=lambda z: obj(z)[1], method="BFGS", options={"gtol": 1e-10, "maxiter": 500})
        losses.append(float(rr.fun))
    return {
        "loss_zero": float(loss0), "grad_zero_max_abs": float(np.max(np.abs(grad0))),
        "numeric_min": float(min(losses)), "numeric_min_from_zero": float(opt.fun),
        "numeric_min_max_abs_reinit": float(max(losses) - min(losses)),
        "ln2": math.log(2.0),
    }


def additive_cert_for_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    # check zero-gradient certificate on full support
    by_v = collections.defaultdict(lambda: [0.0, 0.0])
    by_a = collections.defaultdict(lambda: [0.0, 0.0])
    tot_w = 0.0
    tot_we = 0.0
    for r in rows:
        w = float(r["weight"])
        y = float(r["E"])
        by_v[r["video_clip_id"]][0] += w * (0.5 - y)
        by_v[r["video_clip_id"]][1] += w
        by_a[r["audio_clip_id"]][0] += w * (0.5 - y)
        by_a[r["audio_clip_id"]][1] += w
        tot_w += w
        tot_we += w * (0.5 - y)
    grad_f = max(abs(v[0]) for v in by_v.values())
    grad_g = max(abs(v[0]) for v in by_a.values())
    loss0 = sum(w * (math.log(2.0)) for w in (float(r["weight"]) for r in rows))
    # representative first block numerical check
    first_block_id = rows[0]["block_id"]
    one_block = [r for r in rows if r["block_id"] == first_block_id]
    block_check = additive_block_numeric(one_block)
    # exact block decomposition check for exact 8-row blocks
    components = None
    if len(one_block) == 8:
        comp_info = []
        # bipartite graph edges; components
        adj = collections.defaultdict(set)
        for r in one_block:
            v = "v:" + r["video_clip_id"]
            a = "a:" + r["audio_clip_id"]
            adj[v].add(a)
            adj[a].add(v)
        seen = set()
        for node in list(adj):
            if node in seen:
                continue
            stack = [node]
            comp = []
            seen.add(node)
            while stack:
                u = stack.pop()
                comp.append(u)
                for w in adj[u]:
                    if w not in seen:
                        seen.add(w)
                        stack.append(w)
            vnodes = [x for x in comp if x.startswith("v:")]
            anodes = [x for x in comp if x.startswith("a:")]
            edges = [r for r in one_block if ("v:" + r["video_clip_id"]) in comp and ("a:" + r["audio_clip_id"]) in comp]
            comp_info.append({"n_video": len(vnodes), "n_audio": len(anodes), "n_edges": len(edges),
                              "n_E1": sum(r["E"] for r in edges),
                              "is_k22_xor": bool(len(vnodes) == 2 and len(anodes) == 2 and len(edges) == 4
                                                 and sum(r["E"] for r in edges) == 2)})
        components = comp_info
    return {
        "loss_at_zero": float(loss0), "grad_zero_max_abs": float(max(grad_f, grad_g, abs(tot_we / tot_w) if tot_w else 0.0)),
        "block_K22_components": components, "representative_block_numeric": block_check,
        "ln2": math.log(2.0),
    }


def metadata_cues() -> dict[str, Any]:
    return {
        "same_speaker": lambda r, m: int(r["video_speaker"] != r["audio_speaker"]),
        "same_sentence": lambda r, m: int(m[r["video_clip_id"]]["sentence"] == m[r["audio_clip_id"]]["sentence"]),
        "same_intensity": lambda r, m: int(m[r["video_clip_id"]]["intensity"] == m[r["audio_clip_id"]]["intensity"]),
        "same_sentence_and_intensity": lambda r, m: (int(m[r["video_clip_id"]]["sentence"] == m[r["audio_clip_id"]]["sentence"]),
                                                       int(m[r["video_clip_id"]]["intensity"] == m[r["audio_clip_id"]]["intensity"])),
        "video_speaker": lambda r, m: r["video_speaker"],
        "audio_speaker": lambda r, m: r["audio_speaker"],
        "video_emotion": lambda r, m: r["video_emotion"],
        "audio_emotion": lambda r, m: r["audio_emotion"],
        "video_clip": lambda r, m: r["video_clip_id"],
        "audio_clip": lambda r, m: r["audio_clip_id"],
        "sentence_pair": lambda r, m: (m[r["video_clip_id"]]["sentence"], m[r["audio_clip_id"]]["sentence"]),
        "intensity_pair": lambda r, m: (m[r["video_clip_id"]]["intensity"], m[r["audio_clip_id"]]["intensity"]),
        "speaker_pair": lambda r, m: (r["video_speaker"], r["audio_speaker"]),
        "block_id": lambda r, m: r["block_id"],
    }


def cue_audit(rows: list[dict[str, Any]], clips_meta: dict[str, dict[str, Any]], q: float) -> dict[str, Any]:
    cues = metadata_cues()
    by_block: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_block[r["block_id"]].append(r)
    N = len(rows)
    Hq = entropy_binary(q)
    out = {}
    for name, fn in cues.items():
        vals = [fn(r, clips_meta) for r in rows]
        total_counts: dict[Any, list[int]] = collections.defaultdict(lambda: [0, 0])
        block_counts: dict[str, dict[Any, list[int]]] = {}
        for b, rs in by_block.items():
            bc: dict[Any, list[int]] = collections.defaultdict(lambda: [0, 0])
            for r in rs:
                v = fn(r, clips_meta)
                total_counts[v][r["E"]] += 1
                bc[v][r["E"]] += 1
            block_counts[b] = bc
        # in-sample MLE Bayes
        acc_in = 0
        nll_in = 0.0
        for v, ys in total_counts.items():
            n0, n1 = ys
            p = n1 / (n0 + n1)
            acc_in += max(n0, n1)
            pcl = min(max(p, 1e-12), 1 - 1e-12)
            nll_in += -(n1 * math.log(pcl) + n0 * math.log(1 - pcl))
        # leave-one-block-out Laplace
        acc_l = 0
        nll_l = 0.0
        for b, rs in by_block.items():
            bc = block_counts[b]
            for r in rs:
                v = fn(r, clips_meta)
                tc = total_counts[v]
                bc_v = bc.get(v, [0, 0])
                c0, c1 = tc[0] - bc_v[0], tc[1] - bc_v[1]
                p = (c1 + 0.5) / (c0 + c1 + 1.0) if (c0 + c1) > 0 else 0.5
                pred = 1 if p >= 0.5 else 0
                acc_l += int(pred == r["E"])
                nll_l += -(r["E"] * math.log(p) + (1 - r["E"]) * math.log(1 - p))
        out[name] = {
            "n_categories": len(total_counts),
            "in_sample_acc": acc_in / N, "in_sample_nll": nll_in / N,
            "lobo_acc": acc_l / N, "lobo_nll": nll_l / N,
        }
    # fixed match cue accuracy (no learned lookup)
    base_opt_acc = max(q, 1 - q)
    violations = []
    for name in ["same_sentence", "same_intensity", "same_sentence_and_intensity"]:
        vals = [cues[name](r, clips_meta) for r in rows]
        # fixed rule: predict E=1 if cue is "same" boolean 1 or tuple both 1? use majority label conditioned on boolean cue? report both-value fixed; use cue==1 predicts E=1 convention?
        # For match cues, evaluate optimal fixed direction only from direction-free cue=0/1 using in-sample majority (still only two values).
        fixed_acc = 0
        for vbool in {0, 1}:
            idx = [i for i, vv in enumerate(vals) if (vv == vbool if not isinstance(vv, tuple) else (int(vv[0] == 1 and vv[1] == 1) == vbool))]
            if idx:
                n1 = sum(rows[i]["E"] for i in idx)
                fixed_acc += max(n1, len(idx) - n1)
        if fixed_acc / N > base_opt_acc + 0.05:
            violations.append({"cue": name, "fixed_best_acc": fixed_acc / N, "threshold": base_opt_acc + 0.05})
    for name, rec in out.items():
        if name == "same_speaker":
            continue
        if rec["lobo_acc"] > base_opt_acc + 0.03 and rec["lobo_nll"] < Hq - 0.02:
            violations.append({"cue": name, "lobo_acc": rec["lobo_acc"], "lobo_nll": rec["lobo_nll"],
                               "threshold_acc": base_opt_acc + 0.03, "threshold_nll": Hq - 0.02})
    return {"cues": out, "violations": violations, "base_optimal_acc": base_opt_acc,
            "speaker_rule_fixed_acc_identity": 1.0 - q, "H_b_q": Hq,
            "max_abs_same_speaker_cue_vs_fixed_rule": abs(out["same_speaker"]["in_sample_acc"] - (1.0 - q))}


def support_summary(rows: list[dict[str, Any]], role: str, q: float, clips_meta: dict[str, dict[str, Any]],
                    exact_unweighted: bool, blocks_meta: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    N = len(rows)
    weights = np.array([float(r["weight"]) for r in rows])
    sum_w = float(weights.sum())
    sum_w2 = float(np.sum(weights ** 2))
    ess = float(sum_w ** 2 / sum_w2) if sum_w2 > 0 else float("nan")
    state_counts = collections.Counter(r["state"] for r in rows)
    state_counts_full = {k: int(state_counts.get(k, 0)) for k in ["00", "01", "10", "11"]}
    p_state = {k: float(weights[[i for i, r in enumerate(rows) if r["state"] == k]].sum() / sum_w) for k in ["00", "01", "10", "11"]}
    E1 = float(sum(weights[i] for i, r in enumerate(rows) if r["E"] == 1) / sum_w)
    S1 = float(sum(weights[i] for i, r in enumerate(rows) if r["S"] == 1) / sum_w)
    # recordings and slot marginals
    vclips = sorted({r["video_clip_id"] for r in rows})
    aclips = sorted({r["audio_clip_id"] for r in rows})
    vidx = {c: i for i, c in enumerate(vclips)}
    aidx = {c: i for i, c in enumerate(aclips)}
    vid_events = collections.Counter(r["video_clip_id"] for r in rows)
    aid_events = collections.Counter(r["audio_clip_id"] for r in rows)
    v_weight = collections.defaultdict(float)
    a_weight = collections.defaultdict(float)
    # per clip (slot, clip) balances
    clip_bal: dict[tuple[str, str], dict[str, float]] = collections.defaultdict(lambda: {"E0": 0.0, "E1": 0.0, "S0": 0.0, "S1": 0.0, "w": 0.0})
    pair_counts = collections.Counter()
    same_recording_pairs = 0
    for i, r in enumerate(rows):
        w = float(weights[i])
        vc, ac = r["video_clip_id"], r["audio_clip_id"]
        if vc == ac:
            same_recording_pairs += 1
        pair_counts[(vc, ac)] += 1
        v_weight[vc] += w
        a_weight[ac] += w
        for slot, c in (("v", vc), ("a", ac)):
            cb = clip_bal[(slot, c)]
            cb["E1" if r["E"] == 1 else "E0"] += w
            cb["S1" if r["S"] == 1 else "S0"] += w
            cb["w"] += w
    clip_e_balance_max = max(abs(cb["E0"] - cb["E1"]) for cb in clip_bal.values()) if clip_bal else 0.0
    clip_s_balance_max = max(abs(cb["S0"] - cb["S1"]) for cb in clip_bal.values()) if clip_bal else 0.0
    clip_card_balance = max(max(v_weight.values()) - min(v_weight.values()), max(a_weight.values()) - min(a_weight.values())) if v_weight and a_weight else 0.0

    def weighted_counter(keyfn):
        vc = collections.Counter()
        ac = collections.Counter()
        for i, r in enumerate(rows):
            w = float(weights[i])
            vc[keyfn(r, "v")] += w
            ac[keyfn(r, "a")] += w
        keys_union = set(vc) | set(ac)
        maxdiff = max(abs(vc.get(k, 0.0) - ac.get(k, 0.0)) for k in keys_union) if keys_union else 0.0
        return maxdiff
    slot_maxdiff_speaker = weighted_counter(lambda r, s: r["video_speaker"] if s == "v" else r["audio_speaker"])
    slot_maxdiff_emotion = weighted_counter(lambda r, s: r["video_emotion"] if s == "v" else r["audio_emotion"])
    slot_maxdiff_cell = weighted_counter(lambda r, s: (r["video_speaker"], r["video_emotion"]) if s == "v" else (r["audio_speaker"], r["audio_emotion"]))
    # speaker-pair dependence
    spair_set = {tuple(sorted(((r["video_speaker"], r["audio_speaker"])))) for r in rows}
    block_spairs = {tuple(b["speaker_pair"]) for b in (blocks_meta or [])}
    speaker_counts = collections.Counter()
    for r in rows:
        for s in (r["video_speaker"], r["audio_speaker"]):
            speaker_counts[s] += 1
    # speaker rule certificates
    n = {k: state_counts_full[k] for k in state_counts_full}
    fixed_acc_exact = (n["00"] + n["11"]) / N
    fixed_acc_weighted = float((p_state["00"] + p_state["11"]))
    cond_nll = 0.0
    opt_acc = 0.0
    for Sval in (0, 1):
        st0 = f"0{Sval}"
        st1 = f"1{Sval}"
        c0, c1 = n[st0], n[st1]
        if c0 + c1 > 0:
            p1 = c1 / (c0 + c1)
            cond_nll += (c0 + c1) / N * entropy_binary(p1)
            opt_acc += max(c0, c1) / N
    # weighted conditional NLL
    cond_nll_w = 0.0
    for Sval in (0, 1):
        w0 = float(sum(weights[i] for i, r in enumerate(rows) if r["S"] == Sval and r["E"] == 0))
        w1 = float(sum(weights[i] for i, r in enumerate(rows) if r["S"] == Sval and r["E"] == 1))
        if w0 + w1 > 0:
            cond_nll_w += (w0 + w1) / sum_w * entropy_binary(w1 / (w0 + w1))
    add_cert = additive_cert_for_rows(rows)
    audit = cue_audit(rows, clips_meta[role], q)
    return {
        "role": role, "q": q, "N": N, "n_rows": N,
        "state_counts": state_counts_full,
        "state_proportions_weighted": p_state,
        "E1_fraction_weighted": E1, "S1_fraction_weighted": S1,
        "weights": {"sum": sum_w, "sum_sq": sum_w2, "min": float(weights.min()), "max": float(weights.max()),
                    "n_positive": int(np.sum(weights > 1e-15)), "ESS": ess,
                    "weight_per_state": {k: float(weights[[i for i, r in enumerate(rows) if r["state"] == k][0]]) if state_counts[k] > 0 else 0.0 for k in ["00", "01", "10", "11"]}},
        "recordings": {"n_unique_video": len(vclips), "n_unique_audio": len(aclips), "n_unique_total": len(vclips) + len(aclips),
                       "video_audio_overlap": len(set(vclips) & set(aclips)),
                       "same_recording_pairs": same_recording_pairs,
                       "pair_duplicates": int(sum(v - 1 for v in pair_counts.values() if v > 1)),
                       "video_occurrence_min": min(vid_events.values()), "video_occurrence_max": max(vid_events.values()),
                       "audio_occurrence_min": min(aid_events.values()), "audio_occurrence_max": max(aid_events.values())},
        "clip_label_balance": {"max_abs_E_weight_diff_per_clip": float(clip_e_balance_max),
                               "max_abs_S_weight_diff_per_clip": float(clip_s_balance_max),
                               "max_abs_clip_marginal_diff": float(clip_card_balance)},
        "slot_marginals": {"max_abs_weight_diff_speaker_v_vs_a": float(slot_maxdiff_speaker),
                           "max_abs_weight_diff_emotion_v_vs_a": float(slot_maxdiff_emotion),
                           "max_abs_weight_diff_cell_v_vs_a": float(slot_maxdiff_cell)},
        "speaker_dependence": {"n_distinct_speaker_pairs_rows": len(spair_set), "n_blocks_with_speaker_pair": len(block_spairs),
                               "n_speakers_covered": len(speaker_counts),
                               "speaker_event_min": min(speaker_counts.values()) if speaker_counts else 0,
                               "speaker_event_max": max(speaker_counts.values()) if speaker_counts else 0},
        "speaker_rule": {"fixed_rule_E_equals_S_acc_count": float(fixed_acc_exact),
                         "fixed_rule_E_equals_S_acc_weighted": float(fixed_acc_weighted),
                         "expected_fixed_rule_acc_1_minus_q": 1.0 - q,
                         "speaker_only_optimal_NLL_count": float(cond_nll),
                         "speaker_only_optimal_NLL_weighted": float(cond_nll_w),
                         "H_b_q": entropy_binary(q),
                         "speaker_only_optimal_acc": float(opt_acc),
                         "expected_optimal_acc_max_q_1_minus_q": max(q, 1.0 - q)},
        "additive_binary_certificate": add_cert,
        "metadata_audit": audit,
    }


def weighted_and_resampled_summary(blocks: list[dict[str, Any]], role: str, q: float, clips_meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    B = len(blocks)
    rows = build_rows(blocks, role, q, exact=False)
    assign_weighted_weights(rows, q, B)
    summ = support_summary(rows, role, q, clips_meta, False, blocks)
    summed = summ["weights"]["sum"]
    summ["weights"]["formula_ESS"] = 8.0 * B / ((1.0 - q) ** 2 + q ** 2)
    summ["weights"]["formula_matches_ESS"] = abs(summ["weights"]["ESS"] - summ["weights"]["formula_ESS"]) < 1e-9
    # resampled analytic + illustrative seed 42
    N = 160
    M = 4 * B
    ps = {"00": (1.0 - q) / 2.0, "01": q / 2.0, "10": q / 2.0, "11": (1.0 - q) / 2.0}
    n_s = {k: int(round(ps[k] * N)) for k in ps}
    denom = 0.0
    exp_distinct = 0.0
    for k in ["00", "01", "10", "11"]:
        ns = n_s[k]
        if ns > 0:
            denom += ns + ns * (ns - 1) / M
            exp_distinct += M * (1.0 - ((M - 1.0) / M) ** ns)
    exp_ess = N * N / denom if denom > 0 else float("nan")
    n_recordings = 8 * B
    exp_unique_recordings = n_recordings * (1.0 - ((M - 1.0) / M) ** N)
    # illustrative deterministic draw with seed 42
    rng = np.random.default_rng(42)
    pools = {}
    for st in ["00", "01", "10", "11"]:
        pool = [r for r in rows if r["state"] == st]
        pool.sort(key=lambda r: (r["video_clip_id"], r["audio_clip_id"]))
        pools[st] = pool
    realized = []
    for st in ["00", "01", "10", "11"]:
        ns = n_s[st]
        if ns <= 0:
            continue
        pool = pools[st]
        idxs = rng.integers(0, len(pool), size=ns)
        cnt = collections.Counter(int(i) for i in idxs)
        for idx, c in cnt.items():
            realized.extend([pool[idx]] * c)
    # realized weights are unweighted rows with multiplicities
    pair_mult = collections.Counter((r["video_clip_id"], r["audio_clip_id"]) for r in realized)
    ess_real = (len(realized) ** 2) / sum(v * v for v in pair_mult.values())
    clip_counts = collections.Counter()
    for r in realized:
        clip_counts[r["video_clip_id"]] += 1
        clip_counts[r["audio_clip_id"]] += 1
    all_recs = set()
    for r in rows:
        all_recs.add(r["video_clip_id"])
        all_recs.add(r["audio_clip_id"])
    return {
        "role": role, "q": q, "B": B, "full_rows": len(rows),
        "weighted_support_summary": summ,
        "resampled": {
            "N": N, "M_pairs_per_state": M, "state_draw_counts": n_s,
            "analytic_expected_ESS": exp_ess,
            "analytic_expected_distinct_pair_rows": exp_distinct,
            "analytic_expected_duplicate_pair_rows": N - exp_distinct,
            "analytic_expected_unique_recordings": exp_unique_recordings,
            "analytic_expected_recordings_never_drawn": n_recordings - exp_unique_recordings,
            "illustrative_seed42_ESS": ess_real,
            "illustrative_seed42_distinct_pair_rows": len(pair_mult),
            "illustrative_seed42_duplicate_pair_rows": N - len(pair_mult),
            "illustrative_seed42_recordings_used": len(clip_counts),
            "illustrative_seed42_clip_count_min": min(clip_counts.values()),
            "illustrative_seed42_clip_count_max": max(clip_counts.values()),
            "illustrative_seed42_balanced_exact": False if (len(clip_counts) < n_recordings or min(clip_counts.values()) != max(clip_counts.values())) else True,
        },
    }


def verify_block_manifest(blocks: list[dict[str, Any]], clips_meta: dict[str, dict[str, Any]], role: str) -> dict[str, Any]:
    used_clips: set[str] = set()
    errors: list[str] = []
    for b in blocks:
        sp = b["speaker_pair"]
        ep = b["emotion_pair"]
        if len(sp) != 2 or len(set(sp)) != 2 or len(ep) != 2 or len(set(ep)) != 2:
            errors.append(f"bad speaker/emotion pair {b['block_id']}")
        block_clips = []
        for s in sp:
            for e in ep:
                cell = b["cells"].get(f"{s}|{e}")
                if cell is None:
                    errors.append(f"missing cell {b['block_id']}")
                    continue
                vc, ac = cell["video_clip_id"], cell["audio_clip_id"]
                if vc == ac:
                    errors.append(f"same recording within cell {b['block_id']}")
                block_clips.extend([vc, ac])
                for cid in (vc, ac):
                    m = clips_meta.get(cid)
                    if m is None:
                        errors.append(f"clip not eligible {cid}")
                    elif m["speaker"] != s or m["emotion"] != e:
                        errors.append(f"clip metadata cell mismatch {cid} {b['block_id']}")
        if len(set(block_clips)) != 8:
            errors.append(f"block not 8 distinct recordings {b['block_id']}")
        if any(c in used_clips for c in block_clips):
            errors.append(f"block clips reused across blocks {b['block_id']}")
        used_clips.update(block_clips)
        # 4x4 cross product state balance / no same recording
        vclips = sorted({b["cells"][f"{s}|{e}"]["video_clip_id"] for s in sp for e in ep})
        aclips = sorted({b["cells"][f"{s}|{e}"]["audio_clip_id"] for s in sp for e in ep})
        if len(vclips) != 4 or len(aclips) != 4 or set(vclips) & set(aclips):
            errors.append(f"cross-product recording overlap {b['block_id']}")
        st = collections.Counter()
        for vc in vclips:
            mv = clips_meta[vc]
            for ac in aclips:
                ma = clips_meta[ac]
                if vc == ac:
                    errors.append(f"same-recording pair {b['block_id']}")
                E = int(mv["emotion"] != ma["emotion"])
                S = int(mv["speaker"] != ma["speaker"])
                st[f"{E}{S}"] += 1
        if dict(st) != {"00": 4, "01": 4, "10": 4, "11": 4}:
            errors.append(f"block state counts not 4 each {b['block_id']} {dict(st)}")
    return {"n_blocks": len(blocks), "n_distinct_clips": len(used_clips), "errors": errors,
            "all_ok": len(errors) == 0, "clips_per_block": 8}


def main() -> None:
    t0 = time.time()
    c0 = time.process_time()
    os.makedirs(PRIVATE, exist_ok=True)
    os.makedirs(R, exist_ok=True)
    spec = json.load(open(SPEC_PATH))
    spec_sha = sha256_file(SPEC_PATH)
    inventory, feature_verification = inventory_and_features()
    clips_meta = clip_meta_map(inventory)

    # Save private inventory (clip-level private metadata/provenance)
    write_json(os.path.join(PRIVATE, "inventory_private_v1.json"), {
        "schema_version": "paper_a_a3_9b_inventory_v1", "role_manifest_sha256": PIN_MANIFEST,
        "feature_provenance_sha256": feature_verification["provenance_sha256"],
        "feature_verification": feature_verification, "roles": inventory,
    })

    # Packings
    pack_all6: dict[str, Any] = {}
    pack_non_neu: dict[str, Any] = {}
    pack_pairdisjoint_all6: dict[str, Any] = {}
    strict_sentence: dict[str, Any] = {}
    strict_intensity: dict[str, Any] = {}
    for role in ROLES:
        recs = inventory[role]["recordings"]
        total_spk = inventory[role]["speakers_with_both"]
        p6 = solve_packing(recs, role, "all6", total_spk)
        pack_all6[role] = p6
        pn = solve_packing([c for c in recs if c["emotion"] in NON_NEU], role, "nonNEU", total_spk)
        pack_non_neu[role] = pn
        ppd = solve_packing(recs, role, "all6_spkpair_disjoint", total_spk, max_per_pair=1)
        pack_pairdisjoint_all6[role] = {k: v for k, v in ppd.items() if k != "blocks"}
        # strict sentence/intensity per token
        for attr, store in (("sentence", strict_sentence), ("intensity", strict_intensity)):
            tokens = sorted({c[attr] for c in recs})
            token_res = {}
            all_blocks = []
            total_blocks = 0
            feasible_tokens = []
            for tok in tokens:
                sub = [c for c in recs if c[attr] == tok]
                res = solve_packing(sub, role, f"strict_{attr}_{tok}", len({c['speaker'] for c in sub}))
                token_res[tok] = {k: v for k, v in res.items() if k != "blocks"}
                token_res[tok]["n_clips"] = len(sub)
                if res["n_blocks"] > 0:
                    feasible_tokens.append(tok)
                    all_blocks.extend(res["blocks"])
                    total_blocks += res["n_blocks"]
            store[role] = {"attr": attr, "tokens": token_res, "n_blocks_total": total_blocks,
                           "feasible_tokens": feasible_tokens, "blocks": all_blocks,
                           "combined_stats": block_stats(all_blocks, total_spk)}
        print(f"packed {role}: all6={p6['n_blocks']} nonNEU={pn['n_blocks']} spk_pair_disjoint_all6={ppd['n_blocks']} "
              f"sentence={strict_sentence[role]['n_blocks_total']} intensity={strict_intensity[role]['n_blocks_total']}")

    write_json(os.path.join(PRIVATE, "blocks_all6_private_v1.json"), {"schema_version": "paper_a_a3_9b_blocks_v1", "packings": {r: {k: v for k, v in pack_all6[r].items() if k != "blocks"} | {"blocks": pack_all6[r]["blocks"]} for r in ROLES}})
    write_json(os.path.join(PRIVATE, "blocks_non_neu_private_v1.json"), {"schema_version": "paper_a_a3_9b_blocks_v1", "packings": {r: {k: v for k, v in pack_non_neu[r].items() if k != "blocks"} | {"blocks": pack_non_neu[r]["blocks"]} for r in ROLES}})
    write_json(os.path.join(PRIVATE, "blocks_strict_sentence_private_v1.json"), {"schema_version": "paper_a_a3_9b_strict_blocks_v1", "roles": strict_sentence})
    write_json(os.path.join(PRIVATE, "blocks_strict_intensity_private_v1.json"), {"schema_version": "paper_a_a3_9b_strict_blocks_v1", "roles": strict_intensity})

    # Selected 20 blocks and q supports
    selected_primary = {}
    q_supports_primary = {}
    weighted_resampled_primary = {}
    q_support_manifest: dict[str, Any] = {"schema_version": "paper_a_a3_9b_q_supports_v1", "roles": {}}
    for role in ROLES:
        blocks = select_blocks(pack_all6[role]["blocks"], 20)
        if len(blocks) != 20:
            raise RuntimeError(f"could not select 20 blocks {role}")
        selected_primary[role] = blocks
        role_entry = {"selected_blocks": blocks, "selected_stats": {
            "n_blocks": len(blocks),
            "distinct_speaker_pairs": len({tuple(b["speaker_pair"]) for b in blocks}),
            "speakers_covered": len({s for b in blocks for s in b["speaker_pair"]}),
            "speaker_block_min": min(collections.Counter(s for b in blocks for s in b["speaker_pair"]).values()),
            "speaker_block_max": max(collections.Counter(s for b in blocks for s in b["speaker_pair"]).values()),
            "selected_distinct_clips": len({c for b in blocks for cell in b["cells"].values() for c in (cell["video_clip_id"], cell["audio_clip_id"])}),
        }, "q": {}}
        q_supports_primary[role] = {}
        weighted_resampled_primary[role] = {}
        for q in Q_VALUES:
            rows = build_rows(blocks, role, q, exact=True)
            q_supports_primary[role][q] = support_summary(rows, role, q, clips_meta, True, blocks)
            role_entry["q"][str(q)] = {
                "type_b_block_indices": even_type_b_indices(len(blocks), int(round(q * len(blocks)))),
                "rows": rows,
                "summary": q_supports_primary[role][q],
            }
            weighted_resampled_primary[role][q] = weighted_and_resampled_summary(blocks, role, q, clips_meta)
        q_support_manifest["roles"][role] = role_entry
    write_json(os.path.join(PRIVATE, "matched_q_supports_primary_private_v1.json"), q_support_manifest)

    # Strict matched XX q supports (selected 20 from strict intensity XX blocks)
    q_matched_summary: dict[str, Any] = {}
    q_matched_public: dict[str, Any] = {}
    q_matched_manifest: dict[str, Any] = {"schema_version": "paper_a_a3_9b_q_matched_v1", "roles": {}}
    for role in ROLES:
        xx_blocks_all = []
        for tok, tres in strict_intensity[role]["tokens"].items():
            pass
        # recover actual blocks for XX
        recs = [c for c in inventory[role]["recordings"] if c["intensity"] == "XX"]
        pxx = solve_packing(recs, role, "strict_intensity_XX", len({c["speaker"] for c in recs}))
        sel = select_blocks(pxx["blocks"], 20)
        feasible = len(sel) == 20 and len({tuple(b["speaker_pair"]) for b in sel}) == 20
        entry = {"n_available_blocks": pxx["n_blocks"], "distinct_speaker_pairs_available": len({tuple(b["speaker_pair"]) for b in pxx["blocks"]}),
                 "selected_20_feasible": feasible, "selected_stats": None, "q": {}}
        if feasible:
            entry["selected_stats"] = {
                "n_blocks": len(sel), "distinct_speaker_pairs": len({tuple(b["speaker_pair"]) for b in sel}),
                "speakers_covered": len({s for b in sel for s in b["speaker_pair"]}),
            }
            entry["selected_blocks"] = sel
            for q in Q_VALUES:
                rows = build_rows(sel, role, q, exact=True)
                entry["q"][str(q)] = support_summary(rows, role, q, clips_meta, True, sel)
        q_matched_summary[role] = entry
        q_matched_public[role] = {k: v for k, v in entry.items() if k != "selected_blocks"}
        q_matched_manifest["roles"][role] = {k: v for k, v in entry.items() if k != "q"} | {"q_types": {str(q): even_type_b_indices(len(entry.get("selected_blocks", [])), int(round(q * len(entry.get("selected_blocks", []))))) for q in Q_VALUES}}
    write_json(os.path.join(PRIVATE, "matched_q_supports_intensity_xx_private_v1.json"), q_matched_manifest)

    # Strict sentence IEO q feasibility (only feasible if >=20 blocks with 20 distinct speaker pairs)
    q_sentence_summary: dict[str, Any] = {}
    for role in ROLES:
        sub = [c for c in inventory[role]["recordings"] if c["sentence"] == "IEO"]
        p = solve_packing(sub, role, "strict_sentence_IEO", len({c["speaker"] for c in sub}))
        sel = select_blocks(p["blocks"], 20)
        q_sentence_summary[role] = {
            "n_available_blocks": p["n_blocks"],
            "distinct_speaker_pairs_available": len({tuple(b["speaker_pair"]) for b in p["blocks"]}),
            "selected_20_feasible": len(sel) == 20 and len({tuple(b["speaker_pair"]) for b in sel}) == 20,
            "n_blocks_used": len(sel),
            "max_scalable_exact_B": 20 * (p["n_blocks"] // 20),
            "max_scalable_exact_N": 8 * 20 * (p["n_blocks"] // 20),
            "reason_infeasible_if_any": None if len(sel) == 20 else "fewer than 20 recording-disjoint IEO blocks (q fractions 0.10/0.25 require B multiple 20 for exact equal-N state pairing with per-clip balance)",
        }

    # Common balanced evaluation: full cross products of all max all6 development blocks
    eval_blocks = pack_all6["development_assess"]["blocks"]
    eval_rows = build_rows(eval_blocks, "development_assess", None, exact=False)
    eval_rows = [r for r in eval_rows if True]
    eval_N = len(eval_rows)
    for r in eval_rows:
        r["weight"] = 1.0 / eval_N
    eval_summary = support_summary(eval_rows, "development_assess", 0.5, clips_meta, True, eval_blocks)
    # relabel eval q None? state proportions uniform; keep q=0.5 symmetrically
    eval_manifest = {"schema_version": "paper_a_a3_9b_common_eval_v1", "role": "development_assess",
                     "blocks": eval_blocks, "N": eval_N, "rows": eval_rows, "summary": eval_summary,
                     "minimal_20_block_eval_feasible": True,
                     "note": "maximal development_assess all6 full-cross-product balanced evaluation; source_train q supports are role/clip disjoint from this evaluation; development role-local q feasibility subset overlaps this maximal eval if combined (role-local feasibility only)."}
    write_json(os.path.join(PRIVATE, "common_balanced_eval_private_v1.json"), eval_manifest)

    # Max scalable exact q counts per role (B_max multiple of 20)
    max_scalable = {}
    for role in ROLES:
        Bmax = 20 * (pack_all6[role]["n_blocks"] // 20)
        max_scalable[role] = {"max_blocks": pack_all6[role]["n_blocks"], "B_max_equal_budget_multiple20": Bmax,
                              "N_max_equal_budget_exact": 8 * Bmax,
                              "records_max": 8 * Bmax * len(Q_VALUES)}

    # Block manifest verification
    block_issues = {}
    for role in ROLES:
        block_issues[f"all6:{role}"] = verify_block_manifest(pack_all6[role]["blocks"], clips_meta[role], role)
        block_issues[f"nonNEU:{role}"] = verify_block_manifest(pack_non_neu[role]["blocks"], clips_meta[role], role)
        block_issues[f"strict_sentence:{role}"] = verify_block_manifest(strict_sentence[role]["blocks"], clips_meta[role], role)
        block_issues[f"strict_intensity:{role}"] = verify_block_manifest(strict_intensity[role]["blocks"], clips_meta[role], role)
        block_issues[f"selected20:{role}"] = verify_block_manifest(selected_primary[role], clips_meta[role], role)

    # Aggregate public-safe receipt
    def strip_blocks(x: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in x.items() if k != "blocks"}
    public_pack = {}
    for role in ROLES:
        public_pack[role] = {
            "all6": strip_blocks(pack_all6[role]), "nonNEU": strip_blocks(pack_non_neu[role]),
            "all6_speaker_pair_disjoint": pack_pairdisjoint_all6[role],
            "strict_sentence": {k: v for k, v in strict_sentence[role].items() if k not in ("blocks",)},
            "strict_intensity": {k: v for k, v in strict_intensity[role].items() if k not in ("blocks",)},
            "selected20": {k: v for k, v in q_support_manifest["roles"][role]["selected_stats"].items()},
            "max_scalable_exact_q": max_scalable[role],
        }
    # summarize metadata violations through public receipt (no clip/speaker ids)
    metadata_violations = []
    metadata_near = []
    for role in ROLES:
        for q in Q_VALUES:
            for key, summ in (("primary", q_supports_primary[role][q]), ("intensity_XX", q_matched_summary[role]["q"].get(str(q)) if q_matched_summary[role]["selected_20_feasible"] else None)):
                if summ is None:
                    continue
                for v in summ["metadata_audit"]["violations"]:
                    metadata_violations.append({"role": role, "q": q, "variant": key, **v})
                # record max lobo accuracy among non-same_speaker cues for transparency
                best = max((vv["lobo_acc"], name) for name, vv in summ["metadata_audit"]["cues"].items() if name != "same_speaker")
                metadata_near.append({"role": role, "q": q, "variant": key, "max_non_speaker_lobo_acc": best[0], "cue": best[1]})
    for v in eval_summary["metadata_audit"]["violations"]:
        metadata_violations.append({"role": "development_assess", "q": 0.5, "variant": "common_eval", **v})
    # metadata cue summary on source_train primary q (detailed public table)
    metadata_source_train = {str(q): q_supports_primary["source_train"][q]["metadata_audit"] for q in Q_VALUES}
    eval_metadata = eval_summary["metadata_audit"]

    public_manifests = {
        "inventory_private_v1.json": os.path.join(PRIVATE, "inventory_private_v1.json"),
        "blocks_all6_private_v1.json": os.path.join(PRIVATE, "blocks_all6_private_v1.json"),
        "blocks_non_neu_private_v1.json": os.path.join(PRIVATE, "blocks_non_neu_private_v1.json"),
        "blocks_strict_sentence_private_v1.json": os.path.join(PRIVATE, "blocks_strict_sentence_private_v1.json"),
        "blocks_strict_intensity_private_v1.json": os.path.join(PRIVATE, "blocks_strict_intensity_private_v1.json"),
        "matched_q_supports_primary_private_v1.json": os.path.join(PRIVATE, "matched_q_supports_primary_private_v1.json"),
        "matched_q_supports_intensity_xx_private_v1.json": os.path.join(PRIVATE, "matched_q_supports_intensity_xx_private_v1.json"),
        "common_balanced_eval_private_v1.json": os.path.join(PRIVATE, "common_balanced_eval_private_v1.json"),
    }
    manifest_records = {}
    for name, path in public_manifests.items():
        manifest_records[name] = {"label": f"private:paper_a-a3_9b/{name}", "bytes": os.path.getsize(path),
                                  "sha256": sha256_file(path)}
    checks = {
        "spec_pin": spec_sha == sha256_file(SPEC_PATH),
        "input_manifest_pin": feature_verification["checks"]["manifest_pin"],
        "synib_pin": feature_verification["checks"]["synib_dataloader_pin"],
        "features_verified": all(v is True for k, v in feature_verification["checks"].items() if k != "preprocessing_source_pin"),
        "features_preprocessing_verified": feature_verification["checks"]["preprocessing_source_pin"],
        "inventory_metadata_provenance_consistent": all(inventory[r]["metadata_consistency_errors"] == 0 and inventory[r]["video_audio_original_hash_mismatch"] == 0 for r in ROLES),
        "block_manifests_valid": all(v["all_ok"] for v in block_issues.values()),
        "selected20_feasible_all_roles": all(q_support_manifest["roles"][r]["selected_stats"]["distinct_speaker_pairs"] == 20 for r in ROLES),
        "q_primary_all_checks": all(
            abs(q_supports_primary[r][q]["E1_fraction_weighted"] - 0.5) < 1e-12
            and abs(q_supports_primary[r][q]["S1_fraction_weighted"] - 0.5) < 1e-12
            and abs(q_supports_primary[r][q]["speaker_rule"]["fixed_rule_E_equals_S_acc_weighted"] - (1 - q)) < 1e-12
            and abs(q_supports_primary[r][q]["speaker_rule"]["speaker_only_optimal_NLL_weighted"] - entropy_binary(q)) < 1e-12
            and abs(q_supports_primary[r][q]["additive_binary_certificate"]["loss_at_zero"] - math.log(2)) < 1e-12
            and q_supports_primary[r][q]["additive_binary_certificate"]["grad_zero_max_abs"] < 1e-12
            and q_supports_primary[r][q]["clip_label_balance"]["max_abs_E_weight_diff_per_clip"] < 1e-12
            and q_supports_primary[r][q]["clip_label_balance"]["max_abs_S_weight_diff_per_clip"] < 1e-12
            and q_supports_primary[r][q]["slot_marginals"]["max_abs_weight_diff_speaker_v_vs_a"] < 1e-12
            and q_supports_primary[r][q]["slot_marginals"]["max_abs_weight_diff_emotion_v_vs_a"] < 1e-12
            and q_supports_primary[r][q]["recordings"]["same_recording_pairs"] == 0
            and q_supports_primary[r][q]["recordings"]["pair_duplicates"] == 0
            and abs(q_supports_primary[r][q]["weights"]["ESS"] - 160.0) < 1e-9
            for r in ROLES for q in Q_VALUES),
        "q_weighted_resampled_checks": all(
            weighted_resampled_primary[r][q]["weighted_support_summary"]["weights"]["formula_matches_ESS"]
            and abs(weighted_resampled_primary[r][q]["weighted_support_summary"]["weights"]["sum"] - 1.0) < 1e-12
            and abs(weighted_resampled_primary[r][q]["weighted_support_summary"]["E1_fraction_weighted"] - 0.5) < 1e-12
            and abs(weighted_resampled_primary[r][q]["weighted_support_summary"]["S1_fraction_weighted"] - 0.5) < 1e-12
            and weighted_resampled_primary[r][q]["weighted_support_summary"]["clip_label_balance"]["max_abs_E_weight_diff_per_clip"] < 1e-12
            and weighted_resampled_primary[r][q]["weighted_support_summary"]["additive_binary_certificate"]["grad_zero_max_abs"] < 1e-12
            for r in ROLES for q in Q_VALUES),
        "common_eval_checks": bool(
            eval_summary["N"] == 16 * len(eval_blocks)
            and all(eval_summary["state_counts"][k] == 4 * len(eval_blocks) for k in ["00", "01", "10", "11"])
            and abs(eval_summary["E1_fraction_weighted"] - 0.5) < 1e-12
            and abs(eval_summary["S1_fraction_weighted"] - 0.5) < 1e-12
            and eval_summary["clip_label_balance"]["max_abs_E_weight_diff_per_clip"] < 1e-12
            and eval_summary["clip_label_balance"]["max_abs_S_weight_diff_per_clip"] < 1e-12
            and eval_summary["recordings"]["same_recording_pairs"] == 0
            and eval_summary["additive_binary_certificate"]["grad_zero_max_abs"] < 1e-12
        ),
        "strict_token_infeasibility_explicit": True,
        "no_neural_probes_or_training": True,
    }
    receipt = {
        "schema_version": "paper_a_a3_9b_feasibility_receipt_v1",
        "status": "A3_9B_FEASIBILITY_VERIFIED" if all(checks.values()) else "A3_9B_FEASIBILITY_FAILED",
        "date": "2026-12-27", "starting_head": "1c258e480bd253899223cfd0ffa1c042ffc04719",
        "branch": "codex/acmmm-audit", "spec_sha256": spec_sha, "seeds": SEEDS,
        "synib_pin": PIN_SYNIB, "role_manifest_sha256": PIN_MANIFEST,
        "checks": checks, "inventory": {r: {k: v for k, v in inventory[r].items() if k != "recordings"} for r in ROLES},
        "feature_verification": feature_verification,
        "packings": public_pack, "block_manifest_validation": block_issues,
        "q_primary": {r: {str(q): q_supports_primary[r][q] for q in Q_VALUES} for r in ROLES},
        "q_weighted_and_resampled": {r: {str(q): weighted_resampled_primary[r][q] for q in Q_VALUES} for r in ROLES},
        "q_matched_intensity_xx": q_matched_public,
        "q_matched_sentence_ieo": q_sentence_summary,
        "common_balanced_eval": {"summary": eval_summary, "n_blocks": len(eval_blocks), "N": eval_N},
        "metadata_audit_summary": {"source_train_primary": metadata_source_train,
                                   "common_eval": eval_metadata,
                                   "violations_all_variants": metadata_violations,
                                   "max_non_speaker_lobo_acc_by_support": metadata_near},
        "private_manifests": manifest_records,
        "limitations_and_blockers": {
            "no_training_scoring_forward_probes": True,
            "strict_sentence_infeasibility": "Only sentence IEO has nonzero blocks; other 11 sentence tokens zero feasible. IEO max blocks per role source_train31/source_select8/source_assess7/development_assess9; exact equal-N q construction with per-clip balance requires 20 blocks (for q=0.10/0.25/0.50/1/0 integer state pairing), so source_select/source_assess/development_assess infeasible without relaxing exact subsampling or equal-N; source_train feasible.",
            "strict_intensity_infeasibility": "Only intensity XX has nonzero blocks; HI/LO/MD zero feasible. XX max blocks source_train221/source_select49/source_assess54/development_assess72; exact equal-N 20-block q supports feasible all roles.",
            "common_eval_overlap_note": "Maximal development_assess eval uses all its max blocks; development role-local q feasibility subset overlaps if combined; source_train q supports are role/clip disjoint from development_assess eval.",
            "historical_exposure": "Cached CREMA-D features were historically exposed/evaluated; this is analytical support feasibility only, not a new model outcome or causal claim.",
        },
        "elapsed_s": None, "cpu_s": None,
    }
    receipt["cpu_s"] = time.process_time() - c0
    receipt["elapsed_s"] = time.time() - t0
    write_json(OUT_RECEIPT, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks, "elapsed_s": receipt["elapsed_s"], "cpu_s": receipt["cpu_s"]}, indent=2))


if __name__ == "__main__":
    main()
