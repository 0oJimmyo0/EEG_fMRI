"""A3-9B-R: corrected nuisance audit and controlled support construction (CPU-only, no training/scoring).

Preserves all A3-9B artifacts read-only. Builds corrected chance-relative nuisance diagnostics,
recording-disjoint blocks for four designs (historical all6, XX-only, unrestricted-intensity
slot-fixed sentence, XX-intensity slot-fixed sentence), scalable exact training manifests on
the extended q grid with seed-specific nested disjoint disagreement sets, fixed fully crossed
selection/calibration/evaluation manifests, imbalance minimization, certificates, and transfer diagnostics.
"""
from __future__ import annotations

import collections
import copy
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
PRIVATE_OLD = os.path.join(DATA, "paper_a-a3_9b")
PRIVATE = os.path.join(DATA, "paper_a-a3_9b_r")
MANIFEST_PATH = os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
A3_9B_RECEIPT = os.path.join(R, "A3_9B_FEASIBILITY_RECEIPT.json")
SPEC_PATH = os.path.join(P, "A3_9B_R_CONSTRUCTION_SPEC.json")
OUT_RECEIPT = os.path.join(R, "A3_9B_R_CONSTRUCTION_RECEIPT.json")

ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
FIXED_ROLES = ["source_select", "source_assess", "development_assess"]
Q_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
A3_9B_Q = [0.0, 0.1, 0.25, 0.5, 1.0]
SEEDS = [42, 1027, 3407, 67, 666]
EMOTIONS = ["NEU", "HAP", "SAD", "FEA", "DIS", "ANG"]
NON_NEU = ["HAP", "SAD", "FEA", "DIS", "ANG"]
PIN_MANIFEST = "27e12281b075d543ea33557ae9fd1b128cbc5b0ad122747809884b52632adb55"
PIN_DATALOADER = "1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16"
PIN_SYNIB = "3f3d3b86b7487a51175fe362e3b911ddd4c06e16"
CLIP_RE = re.compile(r"^(?P<speaker>[0-9]+)_(?P<sentence>[A-Z]{3})_(?P<emotion>[A-Z]{3})_(?P<intensity>[A-Z]{2})\.wav$")

DESIGNS = [
    "historical_all6",
    "xx_only",
    "unrestricted_intensity_slot_sentence",
    "xx_slot_sentence",
]
DESIGN_LABELS = {
    "historical_all6": "historical all6 (A3-9B, all intensities/sentences)",
    "xx_only": "XX-only (A3-9B, all sentences)",
    "unrestricted_intensity_slot_sentence": "unrestricted intensity + slot-fixed sentence (video A, audio B)",
    "xx_slot_sentence": "XX intensity + slot-fixed sentence (video A, audio B)",
}


def sha_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def parse_clip(cid: str) -> dict[str, Any]:
    m = CLIP_RE.match(cid)
    if not m:
        raise ValueError(f"bad clip {cid}")
    return {"clip_id": cid, "speaker": m.group(1), "sentence": m.group(2), "emotion": m.group(3),
            "intensity": m.group(4)}


def entropy_binary(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log(p) - (1.0 - p) * math.log(1.0 - p)


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


# -----------------------------------------------------------------------------
# Inventory and A3-9B preservation
# -----------------------------------------------------------------------------
def load_inventory() -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]], dict[str, Any]]:
    if sha_file(MANIFEST_PATH) != PIN_MANIFEST:
        raise ValueError("manifest pin mismatch")
    manifest = json.load(open(MANIFEST_PATH))
    role_rows = {r: sorted([x for x in manifest["rows"] if x["role"] == r], key=lambda z: int(z["row_index_in_role"])) for r in ROLES}
    inv: dict[str, list[dict[str, Any]]] = {}
    meta: dict[str, dict[str, Any]] = {}
    summary = {}
    for role in ROLES:
        rr = role_rows[role]
        vids = {str(x["video_clip_id"]) for x in rr}
        auds = {str(x["audio_source_clip_id"]) for x in rr}
        both = sorted(vids & auds)
        recs = []
        row_by_v = {str(x["video_clip_id"]): x for x in rr}
        for cid in both:
            p = parse_clip(cid)
            row = row_by_v[cid]
            if p["speaker"] != str(row["video_speaker_id"]):
                raise ValueError("speaker metadata mismatch")
            recs.append(p | {"role": role})
            meta[cid] = p | {"role": role}
        inv[role] = recs
        summary[role] = {"n_rows": len(rr), "unique_video": len(vids), "unique_audio_source": len(auds), "eligible": len(both),
                         "speakers": len({r["speaker"] for r in recs})}
    return inv, meta, summary


def preserved_a3_9b_hashes() -> dict[str, Any]:
    files = {
        "receipt": A3_9B_RECEIPT,
        "spec": os.path.join(P, "A3_9B_FEASIBILITY_SPEC.json"),
        "inventory": os.path.join(PRIVATE_OLD, "inventory_private_v1.json"),
        "blocks_all6": os.path.join(PRIVATE_OLD, "blocks_all6_private_v1.json"),
        "blocks_strict_intensity_xx": os.path.join(PRIVATE_OLD, "blocks_strict_intensity_private_v1.json"),
        "matched_q_primary": os.path.join(PRIVATE_OLD, "matched_q_supports_primary_private_v1.json"),
        "matched_q_xx": os.path.join(PRIVATE_OLD, "matched_q_supports_intensity_xx_private_v1.json"),
        "common_eval": os.path.join(PRIVATE_OLD, "common_balanced_eval_private_v1.json"),
    }
    return {k: {"sha256": sha_file(v), "bytes": os.path.getsize(v)} for k, v in files.items()}


# -----------------------------------------------------------------------------
# Corrected nuisance audit (chance-relative; support and LOBO)
# -----------------------------------------------------------------------------
def cue_functions(meta: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        "speaker_derived": {
            "same_speaker": (lambda r: int(r["video_speaker"] != r["audio_speaker"]), "boolean"),
            "speaker_pair": (lambda r: (r["video_speaker"], r["audio_speaker"]), "categorical"),
            "video_speaker": (lambda r: r["video_speaker"], "categorical"),
            "audio_speaker": (lambda r: r["audio_speaker"], "categorical"),
        },
        "sentence_intensity_nuisance": {
            "same_sentence": (lambda r: int(meta[r["video_clip_id"]]["sentence"] == meta[r["audio_clip_id"]]["sentence"]), "boolean"),
            "same_intensity": (lambda r: int(meta[r["video_clip_id"]]["intensity"] == meta[r["audio_clip_id"]]["intensity"]), "boolean"),
            "same_sentence_and_intensity": (lambda r: (int(meta[r["video_clip_id"]]["sentence"] == meta[r["audio_clip_id"]]["sentence"]),
                                                       int(meta[r["video_clip_id"]]["intensity"] == meta[r["audio_clip_id"]]["intensity"])), "categorical"),
            "sentence_pair": (lambda r: (meta[r["video_clip_id"]]["sentence"], meta[r["audio_clip_id"]]["sentence"]), "categorical"),
            "intensity_pair": (lambda r: (meta[r["video_clip_id"]]["intensity"], meta[r["audio_clip_id"]]["intensity"]), "categorical"),
            "video_sentence": (lambda r: meta[r["video_clip_id"]]["sentence"], "categorical"),
            "audio_sentence": (lambda r: meta[r["audio_clip_id"]]["sentence"], "categorical"),
            "video_intensity": (lambda r: meta[r["video_clip_id"]]["intensity"], "categorical"),
            "audio_intensity": (lambda r: meta[r["audio_clip_id"]]["intensity"], "categorical"),
        },
        "recording_identity_nuisance": {
            "video_clip": (lambda r: r["video_clip_id"], "categorical"),
            "audio_clip": (lambda r: r["audio_clip_id"], "categorical"),
        },
        "construction_diagnostic": {
            "block_id": (lambda r: r["block_id"], "categorical"),
        },
    }


def _weighted_metrics(rows: list[dict[str, Any]], probs: list[float], weights: list[float] | None = None) -> dict[str, Any]:
    if weights is None:
        weights = [1.0] * len(rows)
    sw = sum(weights)
    # weighted class totals and confusion; balanced accuracy = 0.5*(TPR+TNR)
    wE0 = sum(w for r, w in zip(rows, weights) if r["E"] == 0)
    wE1 = sum(w for r, w in zip(rows, weights) if r["E"] == 1)
    tp = fn = tn = fp = 0.0
    nll = 0.0
    pred_pos = 0.0
    for r, p, w in zip(rows, probs, weights):
        pred = 1 if p >= 0.5 else 0
        if pred == 1:
            pred_pos += w
        if r["E"] == 1:
            if pred == 1:
                tp += w
            else:
                fn += w
        else:
            if pred == 0:
                tn += w
            else:
                fp += w
        pc = min(max(p, 1e-12), 1.0 - 1e-12)
        nll += w * (-(r["E"] * math.log(pc) + (1 - r["E"]) * math.log(1 - pc)))
    tpr = tp / wE1 if wE1 > 0 else 0.0
    tnr = tn / wE0 if wE0 > 0 else 0.0
    return {"balanced_accuracy": 0.5 * (tpr + tnr), "nll": nll / sw, "brier": sum(w * ((p - r["E"]) ** 2) for r, p, w in zip(rows, probs, weights)) / sw,
            "accuracy": (tp + tn) / sw, "tpr": tpr, "tnr": tnr, "predicted_positive_rate": pred_pos / sw}


def audit_support_chance(rows: list[dict[str, Any]], meta: dict[str, dict[str, Any]],
                         cue_groups: dict[str, dict[str, Any]] | None = None,
                         weights: list[float] | None = None) -> dict[str, Any]:
    """Corrected chance-relative audit: support (in-sample MLE) and LOBO Laplace; balanced acc + NLL + support."""
    if weights is None:
        weights = [1.0] * len(rows)
    by_block: dict[str, list[int]] = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_block[r["block_id"]].append(i)
    N = len(rows)
    out = {"N": N, "n_blocks": len(by_block),
           "E0_support": sum(w for r, w in zip(rows, weights) if r["E"] == 0),
           "E1_support": sum(w for r, w in zip(rows, weights) if r["E"] == 1),
           "chance": {"balanced_accuracy": 0.5, "nll": math.log(2.0), "brier": 0.25},
           "groups": {}}
    for group, cues in (cue_groups or cue_functions(meta)).items():
        gout = {}
        for name, (fn, typ) in cues.items():
            vals = [fn(r) for r in rows]
            total: dict[Any, list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
            block_counts: dict[str, dict[Any, list[float]]] = {}
            for b, idxs in by_block.items():
                bc: dict[Any, list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
                for i in idxs:
                    v = vals[i]
                    w = weights[i]
                    total[v][r := rows[i]["E"]] += w
                    bc[v][r] += w
                block_counts[b] = bc
            # support probabilities (MLE; clipped only in NLL evaluation)
            p_support = []
            for i, v in enumerate(vals):
                c0, c1 = total[v]
                p_support.append(c1 / (c0 + c1) if (c0 + c1) > 0 else 0.5)
            # LOBO Laplace probabilities
            p_lobo = []
            for i, v in enumerate(vals):
                b = rows[i]["block_id"]
                c0 = total[v][0] - block_counts[b].get(v, [0.0, 0.0])[0]
                c1 = total[v][1] - block_counts[b].get(v, [0.0, 0.0])[1]
                p_lobo.append((c1 + 0.5) / (c0 + c1 + 1.0) if (c0 + c1) > 0 else 0.5)
            ms = _weighted_metrics(rows, p_support, weights)
            ml = _weighted_metrics(rows, p_lobo, weights)
            # support statistics
            cat_sizes = [c0 + c1 for c0, c1 in total.values()]
            support = {
                "N": N, "n_blocks": len(by_block),
                "E0_support": out["E0_support"], "E1_support": out["E1_support"],
                "cue_categories": len(total),
                "min_category_support": float(min(cat_sizes)) if cat_sizes else 0.0,
                "max_category_support": float(max(cat_sizes)) if cat_sizes else 0.0,
                "boolean_positive_support": (float(sum(w for v, w in zip(vals, weights) if v == 1)) if typ == "boolean" else None),
                "boolean_positive_rate": (float(sum(w for v, w in zip(vals, weights) if v == 1) / sum(weights)) if typ == "boolean" else None),
            }
            # flags relative to chance (not relative to speaker rule)
            dev_bal = abs(ml["balanced_accuracy"] - 0.5)
            nll_gain = math.log(2.0) - ml["nll"]
            flags = {
                "lobo_balanced_accuracy_deviation_ge_0.05": bool(dev_bal >= 0.05),
                "lobo_nll_improvement_ge_0.02": bool(nll_gain >= 0.02),
                "material_chance_deviation": bool(dev_bal >= 0.05 or nll_gain >= 0.02),
                "support_balanced_accuracy_deviation_ge_0.05": bool(abs(ms["balanced_accuracy"] - 0.5) >= 0.05),
                "support_nll_improvement_ge_0.02": bool(math.log(2.0) - ms["nll"] >= 0.02),
            }
            gout[name] = {
                "cue_type": typ,
                "support": support,
                "support_metrics": ms,
                "lobo_metrics": ml,
                "delta_vs_chance": {"support_balanced_accuracy": ms["balanced_accuracy"] - 0.5,
                                    "support_nll": ms["nll"] - math.log(2.0),
                                    "lobo_balanced_accuracy": ml["balanced_accuracy"] - 0.5,
                                    "lobo_nll": ml["nll"] - math.log(2.0)},
                "flags": flags,
            }
        out["groups"][group] = gout
    return out


def fit_lookup(rows: list[dict[str, Any]], fn, weights: list[float] | None = None) -> dict[Any, float]:
    if weights is None:
        weights = [1.0] * len(rows)
    cnt: dict[Any, list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
    for r, w in zip(rows, weights):
        cnt[fn(r)][r["E"]] += w
    return {v: ((c[1] + 0.5) / (c[0] + c[1] + 1.0)) for v, c in cnt.items()}


def apply_lookup(rows: list[dict[str, Any]], fn, lookup: dict[Any, float], weights: list[float] | None = None) -> dict[str, Any]:
    if weights is None:
        weights = [1.0] * len(rows)
    probs = []
    seen = 0.0
    sw = sum(weights)
    for r, w in zip(rows, weights):
        v = fn(r)
        if v in lookup:
            probs.append(lookup[v]); seen += w
        else:
            probs.append(0.5)
    m = _weighted_metrics(rows, probs, weights)
    return {"metrics": m, "seen_weight_fraction": seen / sw if sw else 0.0,
            "delta_vs_chance": {"balanced_accuracy": m["balanced_accuracy"] - 0.5, "nll": m["nll"] - math.log(2.0)},
            "material_chance_deviation": bool(abs(m["balanced_accuracy"] - 0.5) >= 0.05 or (math.log(2.0) - m["nll"]) >= 0.02)}


# -----------------------------------------------------------------------------
# Block construction
# -----------------------------------------------------------------------------
def validate_blocks(blocks: list[dict[str, Any]], role: str, meta: dict[str, dict[str, Any]],
                    design: str) -> dict[str, Any]:
    errors = []
    used = set()
    for b in blocks:
        sp = b.get("speaker_pair", []); ep = b.get("emotion_pair", [])
        if len(sp) != 2 or len(set(sp)) != 2 or len(ep) != 2 or len(set(ep)) != 2:
            errors.append("pairs")
            continue
        block_clips = []
        vs, as_ = [], []
        for s in sp:
            for e in ep:
                cell = b.get("cells", {}).get(f"{s}|{e}")
                if not cell or set(cell.keys()) != {"video_clip_id", "audio_clip_id"}:
                    errors.append("cell")
                    continue
                vc, ac = cell["video_clip_id"], cell["audio_clip_id"]
                if vc == ac:
                    errors.append("same_recording_cell")
                block_clips += [vc, ac]
                for cid, slot in ((vc, "v"), (ac, "a")):
                    mi = meta.get(cid)
                    if mi is None or mi["role"] != role or mi["speaker"] != s or mi["emotion"] != e:
                        errors.append("meta")
                    if design in ("xx_only", "xx_slot_sentence") and mi is not None and mi["intensity"] != "XX":
                        errors.append("not_xx")
                    if slot == "v":
                        vs.append(mi["sentence"] if mi else None)
                    else:
                        as_.append(mi["sentence"] if mi else None)
        if len(block_clips) != 8 or len(set(block_clips)) != 8:
            errors.append("distinct8")
        if any(c in used for c in block_clips):
            errors.append("block_disjoint")
        used.update(block_clips)
        if design in ("xx_slot_sentence", "unrestricted_intensity_slot_sentence"):
            if len(set(vs)) != 1 or len(set(as_)) != 1:
                errors.append("slot_sentence")
            if b.get("video_sentence") != (vs[0] if len(set(vs)) == 1 else None) or b.get("audio_sentence") != (as_[0] if len(set(as_)) == 1 else None):
                errors.append("slot_sentence_meta")
        # 4x4 state balance / no same recording pair
        if all(c in meta for c in block_clips):
            vc4 = sorted({b["cells"][f"{s}|{e}"]["video_clip_id"] for s in sp for e in ep})
            ac4 = sorted({b["cells"][f"{s}|{e}"]["audio_clip_id"] for s in sp for e in ep})
            if len(vc4) != 4 or len(ac4) != 4 or set(vc4) & set(ac4):
                errors.append("cross_overlap")
            else:
                cnt = collections.Counter()
                for vc in vc4:
                    for ac in ac4:
                        if vc == ac:
                            errors.append("same_recording_pair")
                        cnt[f"{int(meta[vc]['emotion'] != meta[ac]['emotion'])}{int(meta[vc]['speaker'] != meta[ac]['speaker'])}"] += 1
                if dict(cnt) != {"00": 4, "01": 4, "10": 4, "11": 4}:
                    errors.append("state_balance")
    return {"ok": len(errors) == 0, "errors": sorted(set(errors))[:20], "n_blocks": len(blocks), "n_distinct_clips": len(used)}


def dependency_stats(blocks: list[dict[str, Any]], role: str, meta: dict[str, dict[str, Any]], design: str) -> dict[str, Any]:
    spk_counts = collections.Counter()
    spair_counts = collections.Counter()
    epair_counts = collections.Counter()
    emo_counts = collections.Counter()
    for b in blocks:
        spair_counts[tuple(b["speaker_pair"])] += 1
        epair_counts[tuple(b["emotion_pair"])] += 1
        for s in b["speaker_pair"]:
            spk_counts[s] += 1
        for e in b["emotion_pair"]:
            emo_counts[e] += 1
    total_speakers = len({c["speaker"] for c in meta.values() if c["role"] == role})
    total_emotions = len({c["emotion"] for c in meta.values() if c["role"] == role})
    sharing = sum(v * (v - 1) // 2 for v in spk_counts.values())
    # speaker co-occurrence graph components
    adj = collections.defaultdict(set)
    for b in blocks:
        s0, s1 = b["speaker_pair"]
        adj[s0].add(s1); adj[s1].add(s0)
    seen = set(); comps = []
    for node in list(adj):
        if node in seen:
            continue
        stack = [node]; comp = []; seen.add(node)
        while stack:
            u = stack.pop(); comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v); stack.append(v)
        comps.append(len(comp))
    same_sentence_blocks = None
    if design in ("xx_slot_sentence", "unrestricted_intensity_slot_sentence"):
        same_sentence_blocks = sum(1 for b in blocks if b.get("video_sentence") == b.get("audio_sentence"))
    return {
        "n_blocks": len(blocks), "clips_used": 8 * len(blocks),
        "speakers_covered": len(spk_counts), "total_speakers": total_speakers,
        "speaker_block_min": min(spk_counts.values()) if spk_counts else 0,
        "speaker_block_max": max(spk_counts.values()) if spk_counts else 0,
        "speaker_block_mean": float(np.mean(list(spk_counts.values()))) if spk_counts else 0.0,
        "speaker_block_counts": dict(sorted(spk_counts.items(), key=lambda kv: int(kv[0]))),
        "emotions_covered": len(emo_counts), "total_emotions": total_emotions,
        "emotion_block_counts": dict(sorted(emo_counts.items())),
        "distinct_speaker_pairs": len(spair_counts), "max_blocks_per_speaker_pair": max(spair_counts.values()) if spair_counts else 0,
        "speaker_pair_multiplicity_hist": dict(sorted(collections.Counter(spair_counts.values()).items())),
        "distinct_emotion_pairs": len(epair_counts), "max_blocks_per_emotion_pair": max(epair_counts.values()) if epair_counts else 0,
        "block_pairs_sharing_a_speaker": int(sharing),
        "speaker_cooccurrence_components": sorted(comps, reverse=True),
        "same_sentence_slot_blocks": same_sentence_blocks,
    }


def build_simple_capacity_packing(recs: list[dict[str, Any]], role: str, design: str, time_limit: float = 30.0) -> dict[str, Any]:
    """A3-9B-style block packing (2 distinct clips per cell; no slot sentence constraint)."""
    cells = collections.defaultdict(list)
    for c in sorted(recs, key=lambda x: x["clip_id"]):
        cells[(c["speaker"], c["emotion"])].append(c)
    spks = sorted({c["speaker"] for c in recs}, key=int)
    ems = sorted({c["emotion"] for c in recs})
    vars_ = []
    for sp in itertools.combinations(spks, 2):
        for ep in itertools.combinations(ems, 2):
            if all(len(cells.get((s, e), [])) >= 2 for s in sp for e in ep):
                vars_.append((sp, ep))
    if not vars_:
        return {"n_blocks": 0, "blocks": [], "milp_status": "optimal", "milp_message": "no feasible variables",
                "lp_upper_bound": 0.0, "milp_dual_bound": 0.0, "milp_incumbent": 0, "optimality_proven": True,
                "lp_floor_upper_bound": 0}
    cell_list = [(s, e) for s in spks for e in ems]
    cidx = {c: i for i, c in enumerate(cell_list)}
    rr, cc, vv = [], [], []
    for j, (sp, ep) in enumerate(vars_):
        for s in sp:
            for e in ep:
                rr.append(cidx[(s, e)]); cc.append(j); vv.append(1.0)
    A = csr_matrix((vv, (rr, cc)), shape=(len(cell_list), len(vars_)))
    caps = np.array([len(cells.get(c, [])) // 2 for c in cell_list], float)
    lp = linprog(c=-np.ones(len(vars_)), A_ub=A, b_ub=caps, bounds=(0, None), method="highs")
    res = milp(c=-np.ones(len(vars_)), integrality=np.ones(len(vars_)), bounds=Bounds(0, np.inf),
               constraints=LinearConstraint(A, 0, caps), options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    inc = int(round(float(-res.fun))) if res.fun is not None else 0
    dual = float(-res.mip_dual_bound) if getattr(res, "mip_dual_bound", None) is not None else None
    status = "optimal" if res.status == 0 else ("time_limit" if res.status == 1 else f"status_{res.status}")
    blocks = []
    if res.fun is not None:
        x = np.rint(res.x).astype(int)
        ptr = {c: 0 for c in cells}
        for j, (sp, ep) in enumerate(vars_):
            for copy_i in range(int(x[j])):
                block = {"block_id": f"{design}:{role}:{sp[0]}-{sp[1]}:{ep[0]}-{ep[1]}:{copy_i:03d}",
                         "role": role, "design": design, "speaker_pair": list(sp), "emotion_pair": list(ep), "cells": {}}
                for s in sp:
                    for e in ep:
                        cs = cells[(s, e)]; p = ptr[(s, e)]; ptr[(s, e)] = p + 2
                        block["cells"][f"{s}|{e}"] = {"video_clip_id": cs[p]["clip_id"], "audio_clip_id": cs[p + 1]["clip_id"]}
                blocks.append(block)
    return {"n_blocks": len(blocks), "blocks": blocks, "milp_status": status, "milp_message": str(res.message),
            "lp_upper_bound": float(-lp.fun) if lp.success else None,
            "milp_dual_bound": dual, "milp_incumbent": inc,
            "optimality_proven": bool(status == "optimal" and len(blocks) == inc),
            "lp_floor_upper_bound": int(math.floor(float(-lp.fun) + 1e-6)) if lp.success else None}


def load_a3_9b_blocks(design: str) -> dict[str, list[dict[str, Any]]]:
    if design == "historical_all6":
        d = json.load(open(os.path.join(PRIVATE_OLD, "blocks_all6_private_v1.json")))
        out = {role: d["packings"][role]["blocks"] for role in ROLES}
    elif design == "xx_only":
        d = json.load(open(os.path.join(PRIVATE_OLD, "blocks_strict_intensity_private_v1.json")))
        out = {role: copy.deepcopy(d["roles"][role]["blocks"]) for role in ROLES}
    else:
        raise ValueError(design)
    for role in ROLES:
        for b in out[role]:
            b["design"] = design
    return out


def build_slot_sentence_candidates(recs: list[dict[str, Any]], design: str) -> dict[str, Any]:
    cnt = collections.Counter((r["speaker"], r["emotion"], r["sentence"]) for r in recs)
    spks = sorted({r["speaker"] for r in recs}, key=int)
    ems = sorted({r["emotion"] for r in recs})
    sents = sorted({r["sentence"] for r in recs})
    cs = {(s, e): {t for t in sents if cnt[(s, e, t)] > 0} for s in spks for e in ems}
    resources = [(s, e, t) for s in spks for e in ems for t in sents if cnt[(s, e, t)] > 0]
    ridx = {r: i for i, r in enumerate(resources)}
    caps = np.array([cnt[r] for r in resources], int)
    cands = []  # (sp, ep, A, B, same)
    resreq: list[list[tuple[int, int]]] = []
    for sp in itertools.combinations(spks, 2):
        for ep in itertools.combinations(ems, 2):
            common = set.intersection(*(cs[(s, e)] for s in sp for e in ep))
            for A, B in itertools.combinations(sorted(common), 2):
                req = []
                for s in sp:
                    for e in ep:
                        req.append((ridx[(s, e, A)], 1))
                        req.append((ridx[(s, e, B)], 1))
                cands.append((sp, ep, A, B, False)); resreq.append(req)
            for t in sorted(common):
                if all(cnt[(s, e, t)] >= 2 for s in sp for e in ep):
                    req = [(ridx[(s, e, t)], 2) for s in sp for e in ep]
                    cands.append((sp, ep, t, t, True)); resreq.append(req)
    # sparse matrix constraints resources x candidates
    rr, cc, vv = [], [], []
    for j, req in enumerate(resreq):
        for r, c in req:
            rr.append(r); cc.append(j); vv.append(float(c))
    A = csr_matrix((vv, (rr, cc)), shape=(len(resources), len(cands))) if cands else csr_matrix((0, 0))
    return {"cands": cands, "resreq": resreq, "resources": resources, "caps": caps, "A": A, "spks": spks, "ems": ems, "sents": sents,
            "same_sentence_vars": sum(1 for x in cands if x[4])}


def heuristic_pack_slot(cands, resreq, caps, seed: int = 42, trials: int = 60, local_iters: int = 1500) -> list[int]:
    n = len(cands); C = len(caps)
    if n == 0:
        return []
    deg = np.zeros(C, dtype=float)
    for req in resreq:
        for r, c in req:
            deg[r] += 1.0
    static = np.array([sum(c / max(1.0, deg[r]) for r, c in req) for req in resreq])
    rng = np.random.default_rng(seed)
    best_sel: list[int] = []
    for trial in range(trials):
        score = static if trial == 0 else static * (1.0 + 0.35 * rng.normal(size=n))
        order = np.argsort(-score)
        used = np.zeros(C, dtype=np.int16)
        sel = []
        for jj in order:
            j = int(jj)
            ok = True
            for r, c in resreq[j]:
                if used[r] + c > caps[r]:
                    ok = False; break
            if ok:
                for r, c in resreq[j]:
                    used[r] += c
                sel.append(j)
        if len(sel) > len(best_sel):
            best_sel = sel
    # local search (destroy/repair) best-selected set
    if local_iters > 0 and best_sel and n <= 12000:
        cand_by_res: list[list[int]] = [[] for _ in range(C)]
        for j, req in enumerate(resreq):
            for r, c in req:
                if c == 1:
                    cand_by_res[r].append(j)
                else:
                    cand_by_res[r].append(j)
        used = np.zeros(C, dtype=np.int16)
        for j in best_sel:
            for r, c in resreq[j]:
                used[r] += c
        sel = set(best_sel)
        best_count = len(best_sel)
        for _ in range(local_iters):
            if not sel:
                break
            old_count = len(sel)
            k = int(rng.integers(1, 4))
            rem = [int(x) for x in rng.choice(list(sel), size=min(k, len(sel)), replace=False)]
            for j in rem:
                for r, c in resreq[j]:
                    used[r] -= c
                sel.remove(j)
            pool = set()
            for j in rem:
                for r, _ in resreq[j]:
                    pool.update(cand_by_res[r])
            pool_list = list(pool)
            rng.shuffle(pool_list)
            new = []
            for j in pool_list:
                if j in sel:
                    continue
                if all(used[r] + c <= caps[r] for r, c in resreq[j]):
                    for r, c in resreq[j]:
                        used[r] += c
                    sel.add(j); new.append(j)
            if len(sel) < old_count:
                # revert exact removed set if repair did not improve/keep count
                for j in new:
                    for r, c in resreq[j]:
                        used[r] -= c
                    sel.remove(j)
                for j in rem:
                    if all(used[r] + c <= caps[r] for r, c in resreq[j]):
                        for r, c in resreq[j]:
                            used[r] += c
                        sel.add(j)
            if len(sel) > best_count:
                best_count = len(sel); best_sel = sorted(sel)
    return sorted(best_sel)


def extract_selected_variable_multiplicities(sel: list[int] | np.ndarray, cands, x=None) -> list[tuple[int, int]]:
    if x is None:
        return [(int(j), 1) for j in sel]
    out = []
    for j in range(len(cands)):
        k = int(round(float(x[j])))
        if k > 0:
            out.append((j, k))
    return out


def build_blocks_from_selected(role: str, design: str, recs: list[dict[str, Any]], cands, sel_mult: list[tuple[int, int]]) -> list[dict[str, Any]]:
    # pools per cell-sentence sorted by clip id
    pools: dict[tuple[str, str, str], list[str]] = collections.defaultdict(list)
    for r in sorted(recs, key=lambda x: x["clip_id"]):
        pools[(r["speaker"], r["emotion"], r["sentence"])].append(r["clip_id"])
    ptr = {k: 0 for k in pools}
    blocks = []
    # deterministic order: by candidate key (sp,ep,A,B,same)
    sel_mult = sorted(sel_mult, key=lambda jc: (cands[jc[0]][0], cands[jc[0]][1], cands[jc[0]][2], cands[jc[0]][3]))
    for j, mult in sel_mult:
        sp, ep, A, B, same = cands[j]
        for k in range(mult):
            block = {"block_id": f"{design}:{role}:{sp[0]}-{sp[1]}:{ep[0]}-{ep[1]}:{A}-{B}:{j:05d}:{k:02d}",
                     "role": role, "design": design, "speaker_pair": list(sp), "emotion_pair": list(ep),
                     "video_sentence": A, "audio_sentence": B, "cells": {}}
            for s in sp:
                for e in ep:
                    keyv = (s, e, A); keya = (s, e, B)
                    if ptr[keyv] >= len(pools[keyv]) or ptr[keya] >= len(pools[keya]):
                        raise RuntimeError("clip pool overflow")
                    vc = pools[keyv][ptr[keyv]]; ptr[keyv] += 1
                    ac = pools[keya][ptr[keya]]; ptr[keya] += 1
                    if vc == ac:
                        raise RuntimeError("same clip allocation")
                    block["cells"][f"{s}|{e}"] = {"video_clip_id": vc, "audio_clip_id": ac}
            blocks.append(block)
    return blocks


def construct_design_role(role: str, design: str, recs: list[dict[str, Any]], meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if design == "historical_all6":
        blocks = load_a3_9b_blocks("historical_all6")[role]
        # recompute own capacity MILP status/bound
        cap = build_simple_capacity_packing(recs, role, design)
        return {"blocks": blocks, "source": "A3-9B historical_all6 private manifest (read-only)",
                "construction_stats": cap, "source_manifest": "private:paper_a-a3_9b/blocks_all6_private_v1.json"}
    if design == "xx_only":
        blocks = load_a3_9b_blocks("xx_only")[role]
        cap = build_simple_capacity_packing([r for r in recs if r["intensity"] == "XX"], role, design)
        return {"blocks": blocks, "source": "A3-9B strict intensity XX private manifest (read-only)",
                "construction_stats": cap, "source_manifest": "private:paper_a-a3_9b/blocks_strict_intensity_private_v1.json"}
    # new slot-sentence designs
    use = recs if design == "unrestricted_intensity_slot_sentence" else [r for r in recs if r["intensity"] == "XX"]
    prep = build_slot_sentence_candidates(use, design)
    cands, resreq, caps, A = prep["cands"], prep["resreq"], prep["caps"], prep["A"]
    n = len(cands)
    ub = np.array([min(caps[r] // c for r, c in req) for req in resreq], dtype=float) if n else np.zeros(0)
    lp_upper = None; lp_floor = None; lp_status = "not_run"; lp_skipped_large = bool(n > 10000)
    capacity_upper_bound = len(use) // 8
    if n and not lp_skipped_large:
        lp = linprog(c=-np.ones(n), A_ub=A, b_ub=caps.astype(float), bounds=list(zip(np.zeros(n), ub)), method="highs",
                     options={"time_limit": 10.0})
        if lp.success:
            lp_upper = float(-lp.fun); lp_floor = int(math.floor(lp_upper + 1e-6)); lp_status = "optimal"
        else:
            lp_status = "time_limit_or_failure"
    elif lp_skipped_large:
        lp_status = "skipped_large_n_gt_10000_time_limit_avoidance"
    time_limit = 8.0 if n > 10000 else 10.0
    milp_status = "not_run"; milp_message = ""; milp_obj = None; milp_dual = None; milp_gap = None; milp_nodes = None; milp_x = None
    if n:
        try:
            res = milp(c=-np.ones(n), integrality=np.ones(n), bounds=Bounds(np.zeros(n), ub),
                       constraints=LinearConstraint(A, 0, caps.astype(float)),
                       options={"time_limit": time_limit, "mip_rel_gap": 0.0})
            milp_x = res.x if res.x is not None else None
            milp_obj = int(round(float(-res.fun))) if res.fun is not None else None
            raw_dual = getattr(res, "mip_dual_bound", None)
            milp_dual = float(-raw_dual) if raw_dual is not None else None
            milp_gap = float(getattr(res, "mip_gap", 0.0) or 0.0)
            milp_nodes = getattr(res, "mip_node_count", None)
            if res.status == 0:
                milp_status = "optimal"
            elif res.status == 1:
                milp_status = "time_limit"
            else:
                milp_status = f"status_{res.status}"
            milp_message = str(res.message)
        except Exception as e:
            milp_status = "error"; milp_message = str(e)
    heuristic_sel = heuristic_pack_slot(cands, resreq, caps, seed=42, trials=60 if n > 10000 else 100,
                                        local_iters=0 if n > 12000 else 2500)
    heuristic_blocks_count = len(heuristic_sel)
    milp_sel = []
    if milp_x is not None:
        milp_sel = [(j, int(round(float(milp_x[j])))) for j in range(n) if float(milp_x[j]) > 0.5]
    # choose best feasible selection: count blocks (multiplicities)
    heur_mult = [(int(j), 1) for j in heuristic_sel]
    milp_count = sum(m for _, m in milp_sel)
    heur_count = len(heur_mult)
    if milp_count >= heur_count and milp_sel:
        best_mult = milp_sel; best_count = milp_count; best_source = "milp_feasible"
    else:
        best_mult = heur_mult; best_count = heur_count; best_source = "scarcity_greedy"
    blocks = build_blocks_from_selected(role, design, use, cands, best_mult)
    achieved = len(blocks)
    valid_upper = [float(capacity_upper_bound)]
    if lp_upper is not None:
        valid_upper.append(float(lp_upper))
    if milp_dual is not None and math.isfinite(milp_dual) and milp_dual >= achieved - 1e-6 and milp_dual <= capacity_upper_bound + 1e-6:
        valid_upper.append(float(milp_dual))
    observed_milp_valid = bool(milp_dual is not None and math.isfinite(milp_dual) and milp_dual >= achieved - 1e-6 and milp_dual <= capacity_upper_bound + 1e-6)
    upper_achieved = min(valid_upper) if valid_upper else None
    proven = bool(milp_status == "optimal" and upper_achieved is not None and achieved >= math.floor(upper_achieved + 1e-6))
    stats = dependency_stats(blocks, role, meta, design)
    stats["eligible_clips_for_design"] = len(use)
    stats["leftover_clips"] = len(use) - 8 * achieved
    return {
        "blocks": blocks, "source": f"constructed from frozen recordings; best={best_source}",
        "construction_stats": {
            "n_candidates": n, "n_same_sentence_variables": prep["same_sentence_vars"],
            "n_resources": len(prep["resources"]),
            "lp_status": lp_status, "lp_upper_bound": lp_upper, "lp_floor_upper_bound": lp_floor,
            "capacity_upper_bound": capacity_upper_bound,
            "milp_status": milp_status, "milp_message": milp_message, "milp_incumbent": milp_obj,
            "milp_dual_bound": milp_dual, "milp_dual_bound_valid_tight": observed_milp_valid,
            "milp_mip_gap": milp_gap, "milp_node_count": milp_nodes,
            "heuristic_best": heuristic_blocks_count, "milp_feasible_blocks": milp_count,
            "achieved_lower_bound": achieved, "achieved_upper_bound": upper_achieved,
            "optimality_proven": proven, "best_source": best_source, "time_limit_s": time_limit,
        },
        "source_manifest": None,
    }


# -----------------------------------------------------------------------------
# Support certification helpers
# -----------------------------------------------------------------------------
def materialize_fixed_rows(blocks: list[dict[str, Any]], role: str) -> list[dict[str, Any]]:
    rows = []
    N = 16 * len(blocks)
    for bi, b in enumerate(sorted(blocks, key=lambda x: x["block_id"])):
        sp, ep = b["speaker_pair"], b["emotion_pair"]
        for E, S in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            for s in sp:
                for e in ep:
                    asp = s if S == 0 else [x for x in sp if x != s][0]
                    aep = e if E == 0 else [x for x in ep if x != e][0]
                    rows.append({"role": role, "block_index": bi, "block_id": b["block_id"], "block_type": "full",
                                 "video_clip_id": b["cells"][f"{s}|{e}"]["video_clip_id"],
                                 "audio_clip_id": b["cells"][f"{asp}|{aep}"]["audio_clip_id"],
                                 "video_speaker": s, "video_emotion": e, "audio_speaker": asp, "audio_emotion": aep,
                                 "E": E, "S": S, "state": f"{E}{S}", "y": E, "weight": 1.0 / N})
    return rows


def materialize_training_rows(blocks: list[dict[str, Any]], role: str, conflict_ids: set[str]) -> list[dict[str, Any]]:
    rows = []
    N = 8 * len(blocks)
    for bi, b in enumerate(sorted(blocks, key=lambda x: x["block_id"])):
        typ = "B" if b["block_id"] in conflict_ids else "A"
        states = [(0, 1), (1, 0)] if typ == "B" else [(0, 0), (1, 1)]
        sp, ep = b["speaker_pair"], b["emotion_pair"]
        for E, S in states:
            for s in sp:
                for e in ep:
                    asp = s if S == 0 else [x for x in sp if x != s][0]
                    aep = e if E == 0 else [x for x in ep if x != e][0]
                    rows.append({"role": role, "block_index": bi, "block_id": b["block_id"], "block_type": typ,
                                 "video_clip_id": b["cells"][f"{s}|{e}"]["video_clip_id"],
                                 "audio_clip_id": b["cells"][f"{asp}|{aep}"]["audio_clip_id"],
                                 "video_speaker": s, "video_emotion": e, "audio_speaker": asp, "audio_emotion": aep,
                                 "E": E, "S": S, "state": f"{E}{S}", "y": E, "weight": 1.0 / N})
    return rows


def additive_numeric_block(rows: list[dict[str, Any]]) -> dict[str, float]:
    vids = sorted({r["video_clip_id"] for r in rows}); aids = sorted({r["audio_clip_id"] for r in rows})
    vi = {v: i for i, v in enumerate(vids)}; ai = {a: i for i, a in enumerate(aids)}
    X = np.zeros((len(rows), len(vids) + len(aids) + 1)); y = np.zeros(len(rows)); w = np.array([float(r["weight"]) for r in rows])
    w = w / w.sum()
    for k, r in enumerate(rows):
        X[k, vi[r["video_clip_id"]]] = 1; X[k, len(vids) + ai[r["audio_clip_id"]]] = 1; X[k, -1] = 1; y[k] = r["E"]

    def obj(t):
        s = X @ t
        loss = float(np.sum(w * (np.logaddexp(0, s) - y * s)))
        p = 1 / (1 + np.exp(-np.clip(s, -50, 50)))
        return loss, X.T @ (w * (p - y))
    l0, g0 = obj(np.zeros(X.shape[1]))
    res = minimize(lambda t: obj(t)[0], np.zeros(X.shape[1]), jac=lambda t: obj(t)[1], method="BFGS", options={"gtol": 1e-12, "maxiter": 500})
    return {"loss_zero": float(l0), "grad_zero_max_abs": float(np.max(np.abs(g0))), "numeric_min": float(res.fun)}


def support_checks(rows: list[dict[str, Any]], meta: dict[str, dict[str, Any]], role: str, q: float,
                   exact_unweighted: bool, check_additive_numeric: bool = True) -> dict[str, Any]:
    N = len(rows)
    weights = np.array([float(r["weight"]) for r in rows])
    sum_w = float(weights.sum()); sum_w2 = float(np.sum(weights ** 2)); ess = float(sum_w ** 2 / sum_w2) if sum_w2 > 0 else float("nan")
    state_counts = collections.Counter(r["state"] for r in rows)
    E1 = float(sum(weights[i] for i, r in enumerate(rows) if r["E"] == 1) / sum_w)
    S1 = float(sum(weights[i] for i, r in enumerate(rows) if r["S"] == 1) / sum_w)
    vids = sorted({r["video_clip_id"] for r in rows}); aids = sorted({r["audio_clip_id"] for r in rows})
    pair_counts = collections.Counter((r["video_clip_id"], r["audio_clip_id"]) for r in rows)
    same_rec = sum(1 for r in rows if r["video_clip_id"] == r["audio_clip_id"])
    # clip balance weighted
    bal = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    for r, w in zip(rows, weights):
        for slot, cid, sp, em in (("v", r["video_clip_id"], r["video_speaker"], r["video_emotion"]),
                                  ("a", r["audio_clip_id"], r["audio_speaker"], r["audio_emotion"])):
            b = bal[(slot, cid)]
            b[0 if r["E"] == 0 else 1] += w; b[2 if r["S"] == 0 else 3] += w; b[4] += w
    maxE = max(abs(b[0] - b[1]) for b in bal.values()) if bal else 0.0
    maxS = max(abs(b[2] - b[3]) for b in bal.values()) if bal else 0.0
    # clip marginal equality across clips within slot
    vw = collections.defaultdict(float); aw = collections.defaultdict(float)
    for r, w in zip(rows, weights):
        vw[r["video_clip_id"]] += w; aw[r["audio_clip_id"]] += w
    clip_marg = max((max(vw.values()) - min(vw.values())) if vw else 0.0, (max(aw.values()) - min(aw.values())) if aw else 0.0)
    # slot marginals weighted
    def slot_marg(keyfn):
        vc = collections.defaultdict(float); ac = collections.defaultdict(float)
        for r, w in zip(rows, weights):
            vc[keyfn(r, "v")] += w; ac[keyfn(r, "a")] += w
        keys = set(vc) | set(ac)
        return max((abs(vc.get(k, 0.0) - ac.get(k, 0.0)) for k in keys), default=0.0)
    slot_sp = slot_marg(lambda r, s: r["video_speaker"] if s == "v" else r["audio_speaker"])
    slot_em = slot_marg(lambda r, s: r["video_emotion"] if s == "v" else r["audio_emotion"])
    slot_cell = slot_marg(lambda r, s: (r["video_speaker"], r["video_emotion"]) if s == "v" else (r["audio_speaker"], r["audio_emotion"]))
    # labels metadata / role isolation / same recording
    meta_ok = True; role_ok = True
    for r in rows:
        mv, ma = meta.get(r["video_clip_id"]), meta.get(r["audio_clip_id"])
        if mv is None or ma is None:
            meta_ok = False; continue
        if mv["role"] != role or ma["role"] != role:
            role_ok = False
        if int(mv["emotion"] != ma["emotion"]) != r["E"] or int(mv["speaker"] != ma["speaker"]) != r["S"]:
            meta_ok = False
        if mv["speaker"] != r["video_speaker"] or mv["emotion"] != r["video_emotion"] or ma["speaker"] != r["audio_speaker"] or ma["emotion"] != r["audio_emotion"]:
            meta_ok = False
    # per-block K22 decomposition and additive zero gradient
    gv = collections.defaultdict(float); ga = collections.defaultdict(float)
    for r, w in zip(rows, weights):
        ww = float(w) / sum_w
        gv[r["video_clip_id"]] += ww * (0.5 - r["E"]); ga[r["audio_clip_id"]] += ww * (0.5 - r["E"])
    grad_max = max([abs(v) for v in gv.values()] + [abs(v) for v in ga.values()] + [0.0])
    by_b = collections.defaultdict(list)
    for r in rows:
        by_b[r["block_id"]].append(r)
    is_full_block = bool(rows and rows[0].get("block_type") == "full")
    rows_per_block_expected = 16 if is_full_block else 8
    if len(by_b) != N // rows_per_block_expected or any(len(rs) != rows_per_block_expected for rs in by_b.values()):
        k22_ok = None
    elif is_full_block:
        k22_ok = None  # full 4x4 block is K4,4; additive certificate is global zero-gradient/ln2 + numeric
    else:
        k22_ok = True
        for bid, rs in by_b.items():
            if len(rs) != 8:
                k22_ok = False; break
            adj = collections.defaultdict(set)
            for r in rs:
                v, a = "v:" + r["video_clip_id"], "a:" + r["audio_clip_id"]
                adj[v].add(a); adj[a].add(v)
            seen = set(); comps = []
            for node in list(adj):
                if node in seen:
                    continue
                stack = [node]; comp = []; seen.add(node)
                while stack:
                    u = stack.pop(); comp.append(u)
                    for nx in adj[u]:
                        if nx not in seen:
                            seen.add(nx); stack.append(nx)
                comps.append(comp)
            if len(comps) != 2:
                k22_ok = False; break
            for comp in comps:
                ed = [r for r in rs if ("v:" + r["video_clip_id"]) in comp and ("a:" + r["audio_clip_id"]) in comp]
                if not (len([x for x in comp if x.startswith("v:")]) == 2 and len([x for x in comp if x.startswith("a:")]) == 2 and len(ed) == 4 and sum(r["E"] for r in ed) == 2):
                    k22_ok = False; break
            if not k22_ok:
                break
    # speaker rule metrics (weighted)
    fixed_acc = 0.0; opt_acc = 0.0; opt_nll = 0.0
    for sv in (0, 1):
        w0 = sum(float(weights[i]) for i, r in enumerate(rows) if r["S"] == sv and r["E"] == 0)
        w1 = sum(float(weights[i]) for i, r in enumerate(rows) if r["S"] == sv and r["E"] == 1)
        ws = w0 + w1
        if ws > 0:
            fixed_acc += (w0 if sv == 0 else w1) / sum_w
            p1 = w1 / ws
            opt_nll += ws / sum_w * entropy_binary(p1)
            opt_acc += max(w0, w1) / sum_w
    numeric = None
    if check_additive_numeric:
        # test one representative block of each present type
        for typ in sorted({r["block_type"] for r in rows}):
            bid = next(r["block_id"] for r in rows if r["block_type"] == typ)
            numeric = additive_numeric_block([r for r in rows if r["block_id"] == bid])
            break
    return {
        "N": N, "n_blocks": len(by_b), "state_counts": {k: int(state_counts.get(k, 0)) for k in ["00", "01", "10", "11"]},
        "E1_fraction": E1, "S1_fraction": S1, "weights_sum": sum_w, "ESS": ess,
        "n_unique_video": len(vids), "n_unique_audio": len(aids), "same_recording_pairs": int(same_rec),
        "pair_duplicates": int(sum(v - 1 for v in pair_counts.values() if v > 1)),
        "clip_balance_max_abs_E": float(maxE), "clip_balance_max_abs_S": float(maxS), "clip_marginal_max_abs_diff": float(clip_marg),
        "slot_marginals_max_abs_diff": {"speaker": float(slot_sp), "emotion": float(slot_em), "cell": float(slot_cell)},
        "labels_meta_consistent": bool(meta_ok), "role_local_clips": bool(role_ok),
        "additive_grad_zero_max_abs": float(grad_max), "additive_loss_zero": math.log(2.0),
        "block_K22_XOR_ok": k22_ok, "additive_numeric_representative": numeric,
        "speaker_rule": {"fixed_E_equals_S_acc": float(fixed_acc), "expected_fixed_acc_1_minus_q": 1.0 - q,
                         "speaker_only_optimal_NLL": float(opt_nll), "H_b_q": entropy_binary(q),
                         "speaker_only_optimal_acc": float(opt_acc), "expected_optimal_acc": max(q, 1.0 - q)},
        "source_checks_ok": bool(meta_ok and role_ok and same_rec == 0 and maxE < 1e-12 and maxS < 1e-12 and clip_marg < 1e-12
                                and slot_sp < 1e-12 and slot_em < 1e-12 and slot_cell < 1e-12 and grad_max < 1e-12 and (k22_ok is not False)
                                and len(by_b) == N // rows_per_block_expected and len(pair_counts) == N),
    }


# -----------------------------------------------------------------------------
# Imbalance-minimized nested seed assignments
# -----------------------------------------------------------------------------
def select_training_blocks(blocks: list[dict[str, Any]], B_train: int) -> list[dict[str, Any]]:
    cur = sorted(blocks, key=lambda b: b["block_id"])
    while len(cur) > B_train:
        spc = collections.Counter(); epc = collections.Counter()
        for b in cur:
            for s in b["speaker_pair"]:
                spc[s] += 1
            for e in b["emotion_pair"]:
                epc[e] += 1
        best = None; best_score = None
        for b in cur:
            harm = 0.0
            for s in b["speaker_pair"]:
                harm += (1000.0 if spc[s] == 1 else 0.0) + 1.0 / spc[s]
            for e in b["emotion_pair"]:
                harm += (1000.0 if epc[e] == 1 else 0.0) + 1.0 / epc[e]
            score = (harm, b["block_id"])
            if best_score is None or score < best_score:
                best_score = score; best = b
        cur.remove(best)
    return sorted(cur, key=lambda b: b["block_id"])


def optimize_nested_assignment(blocks: list[dict[str, Any]], design: str, seed: int,
                               n_iters: int = 60000) -> dict[str, Any]:
    B = len(blocks)
    assert B % 20 == 0
    blocks = sorted(blocks, key=lambda b: b["block_id"])
    block_ids = [b["block_id"] for b in blocks]
    q_m = [int(round(q * B)) for q in Q_GRID]
    # layer sizes between consecutive q levels (6 layers for 7 q levels; q0->q1,...,q5->q6)
    layer_sizes = [q_m[i + 1] - q_m[i] for i in range(6)]
    rng = np.random.default_rng(seed)
    # features dense speaker/emotion incidence
    speakers = sorted({s for b in blocks for s in b["speaker_pair"]}, key=int)
    emotions = sorted({e for b in blocks for e in b["emotion_pair"]})
    sidx = {s: i for i, s in enumerate(speakers)}; eidx = {e: i for i, e in enumerate(emotions)}
    S = len(speakers); E = len(emotions)
    block_sp = [[sidx[s] for s in b["speaker_pair"]] for b in blocks]
    block_em = [[eidx[e] for e in b["emotion_pair"]] for b in blocks]
    total_S = np.zeros(S); total_E = np.zeros(E)
    for b in blocks:
        for s in b["speaker_pair"]:
            total_S[sidx[s]] += 1
        for e in b["emotion_pair"]:
            total_E[eidx[e]] += 1
    # initial random layers
    perm = rng.permutation(B)
    layer_of = np.zeros(B, dtype=int)
    layers = []
    pos = 0
    for l, sz in enumerate(layer_sizes):
        ids = [int(x) for x in perm[pos:pos + sz]]
        layers.append(ids)
        for bi in ids:
            layer_of[bi] = l
        pos += sz
    # interior prefix conflict counts for t=0..4 (q=.1,...,.9)
    cS = np.zeros((5, S)); cE = np.zeros((5, E))
    for bi in range(B):
        l = int(layer_of[bi])
        if l <= 4:
            for t in range(l, 5):
                for si in block_sp[bi]:
                    cS[t, si] += 1
                for ei in block_em[bi]:
                    cE[t, ei] += 1

    def tv_objective(cS_, cE_):
        tot = 0.0
        for t in range(5):
            m = q_m[t + 1]
            if m <= 0 or m >= B:
                continue
            a = cS_[t] / (2.0 * m); b = (total_S - cS_[t]) / (2.0 * (B - m))
            tot += 0.5 * float(np.abs(a - b).sum())
            a = cE_[t] / (2.0 * m); b = (total_E - cE_[t]) / (2.0 * (B - m))
            tot += 0.5 * float(np.abs(a - b).sum())
        return tot

    obj = tv_objective(cS, cE); initial_obj = obj
    best_obj = obj; best_layer = layer_of.copy(); best_cS = cS.copy(); best_cE = cE.copy()
    temp0 = 0.05; temp1 = 0.001
    for it in range(n_iters):
        l1, l2 = rng.integers(0, 6, size=2)
        if l1 == l2 or not layers[l1] or not layers[l2]:
            continue
        p1 = int(rng.integers(0, len(layers[l1]))); p2 = int(rng.integers(0, len(layers[l2])))
        b1 = layers[l1][p1]; b2 = layers[l2][p2]
        lo, hi = (int(l1), int(l2)) if l1 < l2 else (int(l2), int(l1))
        # affected t in [lo, hi-1] clipped 0..4; block originally in layer l contributes if t>=l
        # new counts for affected t: remove block originally in l_low? general:
        # b1 moves l1->l2, b2 moves l2->l1.
        affected = [t for t in range(5) if (l1 <= t) != (l2 <= t)]
        if not affected:
            continue
        old_contrib = 0.0; new_contrib = 0.0
        # compute delta objective directly
        delta_counts_S = {}; delta_counts_E = {}
        for t in affected:
            old_tv = 0.0
            m = q_m[t + 1]
            a = cS[t] / (2 * m); b = (total_S - cS[t]) / (2 * (B - m)); old_tv += 0.5 * float(np.abs(a - b).sum())
            a = cE[t] / (2 * m); b = (total_E - cE[t]) / (2 * (B - m)); old_tv += 0.5 * float(np.abs(a - b).sum())
            cs_new = cS[t].copy(); ce_new = cE[t].copy()
            # remove old contributions, add new for b1,b2 depending whether t>=l1/l2
            if l1 <= t:
                for si in block_sp[b1]: cs_new[si] -= 1
                for ei in block_em[b1]: ce_new[ei] -= 1
            if l2 <= t:
                for si in block_sp[b2]: cs_new[si] -= 1
                for ei in block_em[b2]: ce_new[ei] -= 1
            if l2 <= t:
                for si in block_sp[b1]: cs_new[si] += 1
                for ei in block_em[b1]: ce_new[ei] += 1
            if l1 <= t:
                for si in block_sp[b2]: cs_new[si] += 1
                for ei in block_em[b2]: ce_new[ei] += 1
            a = cs_new / (2 * m); b = (total_S - cs_new) / (2 * (B - m)); new_tv = 0.5 * float(np.abs(a - b).sum())
            a = ce_new / (2 * m); b = (total_E - ce_new) / (2 * (B - m)); new_tv += 0.5 * float(np.abs(a - b).sum())
            old_contrib += old_tv; new_contrib += new_tv
            delta_counts_S[t] = cs_new - cS[t]; delta_counts_E[t] = ce_new - cE[t]
        delta = new_contrib - old_contrib
        temp = temp0 * ((temp1 / temp0) ** (it / max(1, n_iters - 1)))
        accept = delta < -1e-12 or (delta <= 1e-12 and rng.random() < 0.5) or (rng.random() < math.exp(-delta / max(1e-12, temp)))
        if accept:
            for t in affected:
                cS[t] += delta_counts_S[t]; cE[t] += delta_counts_E[t]
            layers[l1][p1], layers[l2][p2] = b2, b1
            layer_of[b1] = l2; layer_of[b2] = l1
            obj += delta
            if obj < best_obj - 1e-12:
                best_obj = obj; best_layer = layer_of.copy(); best_cS = cS.copy(); best_cE = cE.copy()
    # rebuild layers from best_layer
    best_layers = [[] for _ in range(6)]
    for bi in range(B):
        best_layers[int(best_layer[bi])].append(block_ids[bi])
    for l in best_layers:
        l.sort()
    # conflict sets at each q
    q_conflicts = []
    metrics_by_q = {}
    for qi, (q, m) in enumerate(zip(Q_GRID, q_m)):
        if qi == 0:
            conf = []
        else:
            conf = []
            # q_i includes layers 0..qi-1 (for qi=6 all six)
            for l in range(min(qi, 6)):
                conf.extend(best_layers[l])
        conf_set = sorted(conf)
        q_conflicts.append({"q": q, "n_conflict_blocks": len(conf_set), "n_agreement_blocks": B - len(conf_set),
                            "conflict_block_ids": conf_set})
        if 0 < qi < 6 and m > 0 and m < B:
            cSq = best_cS[qi - 1]; cEq = best_cE[qi - 1]
            # recompute from conflict sets to avoid index assumptions
            cSq = np.zeros(S); cEq = np.zeros(E)
            for bid in conf_set:
                bi = block_ids.index(bid)
                for si in block_sp[bi]: cSq[si] += 1
                for ei in block_em[bi]: cEq[ei] += 1
            aS = cSq / (2 * m); bS = (total_S - cSq) / (2 * (B - m))
            aE = cEq / (2 * m); bE = (total_E - cEq) / (2 * (B - m))
            metrics_by_q[str(q)] = {
                "q": q, "n_conflict_blocks": m, "n_agreement_blocks": B - m,
                "speaker_tv_imbalance": float(0.5 * np.abs(aS - bS).sum()),
                "speaker_max_abs_proportion_diff": float(np.abs(aS - bS).max()),
                "emotion_tv_imbalance": float(0.5 * np.abs(aE - bE).sum()),
                "emotion_max_abs_proportion_diff": float(np.abs(aE - bE).max()),
                "conflict_speaker_counts": dict(sorted((speakers[i], int(cSq[i])) for i in range(S) if cSq[i] > 0)),
                "agreement_speaker_counts": dict(sorted((speakers[i], int(total_S[i] - cSq[i])) for i in range(S) if total_S[i] - cSq[i] > 0)),
                "conflict_emotion_counts": dict(sorted((emotions[i], int(cEq[i])) for i in range(E))),
                "agreement_emotion_counts": dict(sorted((emotions[i], int(total_E[i] - cEq[i])) for i in range(E))),
            }
        else:
            metrics_by_q[str(q)] = {"q": q, "n_conflict_blocks": len(conf_set), "n_agreement_blocks": B - len(conf_set),
                                    "speaker_tv_imbalance": None, "speaker_max_abs_proportion_diff": None,
                                    "emotion_tv_imbalance": None, "emotion_max_abs_proportion_diff": None,
                                    "note": "agreement/conflict side empty at endpoint"}
    assignment_payload = {"design": design, "role": "source_train", "seed": seed, "q_grid": Q_GRID,
                          "q_conflicts": [{"q": x["q"], "conflict_block_ids": x["conflict_block_ids"]} for x in q_conflicts]}
    assignment_hash = sha_obj(assignment_payload)
    return {"seed": seed, "q_grid": Q_GRID, "B": B, "layers_sorted": best_layers,
            "layer_sizes": layer_sizes, "q_conflicts": q_conflicts, "imbalance_by_q": metrics_by_q,
            "initial_imbalance_objective": float(initial_obj), "achieved_imbalance_objective": float(best_obj),
            "assignment_hash": assignment_hash}


# -----------------------------------------------------------------------------
# New-support metadata transfer audit
# -----------------------------------------------------------------------------
def transfer_summary(fit_sets: dict[str, list[dict[str, Any]]], target_sets: dict[str, list[dict[str, Any]]],
                     meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    groups = cue_functions(meta)
    keys = ["same_sentence", "same_intensity", "sentence_pair", "intensity_pair", "same_speaker", "speaker_pair"]
    cuefn = {}
    for g in groups.values():
        for k, (fn, typ) in g.items():
            cuefn[k] = fn
    out = {}
    for fit_name, fit_rows in fit_sets.items():
        for tgt_name, tgt_rows in target_sets.items():
            if fit_name == tgt_name:
                continue
            key = f"{fit_name}->{tgt_name}"
            out[key] = {}
            for cue in keys:
                lk = fit_lookup(fit_rows, cuefn[cue])
                res = apply_lookup(tgt_rows, cuefn[cue], lk)
                out[key][cue] = res
    max_bal = {}; flags = []
    for k, cues in out.items():
        for cue, res in cues.items():
            dev = abs(res["metrics"]["balanced_accuracy"] - 0.5)
            if cue not in max_bal or dev > max_bal[cue]["max_abs_balanced_acc_deviation"]:
                max_bal[cue] = {"max_abs_balanced_acc_deviation": dev, "transfer": k,
                                "balanced_accuracy": res["metrics"]["balanced_accuracy"],
                                "nll": res["metrics"]["nll"]}
            if res["material_chance_deviation"]:
                flags.append({"transfer": k, "cue": cue, **res["delta_vs_chance"], "seen_weight_fraction": res["seen_weight_fraction"]})
    return {"n_ordered_pairs": len(out), "max_deviation_by_cue": max_bal, "material_transfer_flags": flags}


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    t0 = time.time(); c0 = time.process_time()
    os.makedirs(PRIVATE, exist_ok=True); os.makedirs(R, exist_ok=True)
    spec = json.load(open(SPEC_PATH)); spec_sha = sha_file(SPEC_PATH)
    old_hashes_before = preserved_a3_9b_hashes()
    inv, meta, inv_summary = load_inventory()

    # ---------------- Step 1: corrected nuisance audit of unchanged A3-9B ----------------
    p3b = json.load(open(os.path.join(PRIVATE_OLD, "matched_q_supports_primary_private_v1.json")))["roles"]
    audit3b_primary = {}
    for role in ROLES:
        audit3b_primary[role] = {}
        for q in A3_9B_Q:
            rows = p3b[role]["q"][str(q)]["rows"]
            audit3b_primary[role][str(q)] = audit_support_chance(rows, meta)
    # A3-9B XX q supports reconstructed from stored blocks/q_types
    x3b = json.load(open(os.path.join(PRIVATE_OLD, "matched_q_supports_intensity_xx_private_v1.json")))["roles"]
    audit3b_xx = {}
    for role in ROLES:
        audit3b_xx[role] = {}
        sel = x3b[role].get("selected_blocks", [])
        for q in A3_9B_Q:
            # reconstruct using stored q_types if present
            tidx = set(x3b[role]["q_types"][str(q)])
            selected_sorted = sorted(sel, key=lambda b: b["block_id"])
            conf = {selected_sorted[i]["block_id"] for i in tidx}
            rows = materialize_training_rows(selected_sorted, role, conf)
            audit3b_xx[role][str(q)] = audit_support_chance(rows, meta)
    ev3b = json.load(open(os.path.join(PRIVATE_OLD, "common_balanced_eval_private_v1.json")))
    audit3b_eval = audit_support_chance(ev3b["rows"], meta)

    # ---------------- Step 2: four block designs ----------------
    design_results: dict[str, Any] = {d: {} for d in DESIGNS}
    block_lists: dict[str, dict[str, list[dict[str, Any]]]] = {d: {} for d in DESIGNS}
    for design in DESIGNS:
        for role in ROLES:
            recs = inv[role]
            if design == "xx_only":
                recs_use = [r for r in recs if r["intensity"] == "XX"]
            elif design == "xx_slot_sentence":
                recs_use = [r for r in recs if r["intensity"] == "XX"]
            else:
                recs_use = recs
            res = construct_design_role(role, design, recs, meta)
            blocks = res["blocks"]
            val = validate_blocks(blocks, role, meta, design)
            stats = dependency_stats(blocks, role, meta, design)
            stats["eligible_clips_for_design"] = len(recs_use)
            stats["leftover_clips"] = len(recs_use) - 8 * len(blocks)
            design_results[design][role] = {
                "n_blocks": len(blocks), "block_validation": val, "dependency_stats": stats,
                "source": res["source"], "construction_stats": res["construction_stats"],
                "source_manifest": res["source_manifest"],
            }
            block_lists[design][role] = blocks
            print(f"design {design} role {role}: blocks={len(blocks)} valid={val['ok']} status={res['construction_stats'].get('milp_status')} "
                  f"bound={res['construction_stats'].get('achieved_upper_bound')} proved={res['construction_stats'].get('optimality_proven')}")

    # ---------------- Step 3: manifests for each construction ----------------
    manifests_private: dict[str, Any] = {"schema_version": "paper_a_a3_9b_r_manifests_v1", "designs": {}}
    manifest_summary: dict[str, Any] = {}
    for design in DESIGNS:
        design_blocks = block_lists[design]
        all_train = design_blocks["source_train"]
        M = len(all_train)
        B_train = 20 * (M // 20)
        feasible_training = B_train >= 20
        if feasible_training:
            train_blocks = select_training_blocks(all_train, B_train)
            train_ids = {b["block_id"] for b in train_blocks}
            excluded = sorted(b["block_id"] for b in all_train if b["block_id"] not in train_ids)
            seed_outputs = {}
            for seed in SEEDS:
                seed_outputs[str(seed)] = optimize_nested_assignment(train_blocks, design, seed)
            training_summary = {
                "source_train_pool_blocks": M, "B_train": B_train, "excluded_blocks": len(excluded),
                "excluded_block_ids": excluded, "N_train_rows": 8 * B_train,
                "q_grid": Q_GRID, "q_grid_divisible": all(abs(q * B_train - round(q * B_train)) < 1e-9 for q in Q_GRID),
                "recording_pool_identical_across_q_seeds": True,
                "unique_training_recordings": len({c for b in train_blocks for cell in b["cells"].values() for c in (cell["video_clip_id"], cell["audio_clip_id"])}),
                "seeds": seed_outputs,
                "training_block_ids": [b["block_id"] for b in train_blocks],
            }
            # materialize seed42 rows for all q for checks + audit
            seed42 = seed_outputs["42"]
            train_support_checks = {}
            train_audit_seed42 = {}
            for qi, q in enumerate(Q_GRID):
                conf = set(seed42["q_conflicts"][qi]["conflict_block_ids"])
                rows = materialize_training_rows(train_blocks, "source_train", conf)
                chk = support_checks(rows, meta, "source_train", q, True, check_additive_numeric=True)
                au = audit_support_chance(rows, meta)
                train_support_checks[str(q)] = {"support_checks": chk,
                                                "nuisance_flags": {c: au["groups"]["sentence_intensity_nuisance"][c]["flags"]["material_chance_deviation"] for c in ["same_sentence", "same_intensity", "sentence_pair", "intensity_pair"]}}
                train_audit_seed42[str(q)] = au
            training_summary["seed42_support_checks"] = train_support_checks
            # all-seed support checks summary (state formulas; verify selected rows for every seed/q)
            all_seed_ok = True; all_seed_state_ok = True; all_seed_clip_ok = True
            for seed in SEEDS:
                so = seed_outputs[str(seed)]
                for qi, q in enumerate(Q_GRID):
                    conf = set(so["q_conflicts"][qi]["conflict_block_ids"])
                    nC = len(conf); nA = B_train - nC
                    exp_counts = {"00": 4 * nA, "01": 4 * nC, "10": 4 * nC, "11": 4 * nA}
                    rows = materialize_training_rows(train_blocks, "source_train", conf)
                    chk = support_checks(rows, meta, "source_train", q, True, check_additive_numeric=False)
                    if chk["state_counts"] != exp_counts or abs(chk["speaker_rule"]["fixed_E_equals_S_acc"] - (1 - q)) > 1e-12:
                        all_seed_state_ok = False
                    if not chk["source_checks_ok"] or abs(chk["ESS"] - 8 * B_train) > 1e-9:
                        all_seed_clip_ok = False
                # nested check
                prev = set()
                for qc in so["q_conflicts"]:
                    cur = set(qc["conflict_block_ids"])
                    if not prev <= cur or len(cur) != qc["n_conflict_blocks"]:
                        all_seed_ok = False
                    prev = cur
                if len(prev) != B_train:
                    all_seed_ok = False
                if so["assignment_hash"] != sha_obj({"design": design, "role": "source_train", "seed": int(so["seed"]), "q_grid": Q_GRID,
                                                      "q_conflicts": [{"q": x["q"], "conflict_block_ids": x["conflict_block_ids"]} for x in so["q_conflicts"]]}):
                    all_seed_ok = False
            training_summary["all_seed_nested_and_manifest_checks"] = bool(all_seed_ok and all_seed_state_ok and all_seed_clip_ok)
            training_summary["seed42_nuisance_audit"] = train_audit_seed42
        else:
            training_summary = {"source_train_pool_blocks": M, "B_train": 0, "feasible": False,
                                "reason": "fewer than 20 recording-disjoint source_train blocks (q-grid divisibility requires B multiple 20; minimum 20)"}
            train_blocks = []; excluded = []
        # fixed selection/calibration/evaluation using all eligible controlled blocks
        fixed_summary = {}
        fixed_rows_store = {}
        fixed_audit = {}
        for role in FIXED_ROLES:
            blocks = sorted(design_blocks[role], key=lambda b: b["block_id"])
            if not blocks:
                fixed_summary[role] = {"feasible": False, "reason": "zero eligible controlled blocks in role"}
                continue
            rows = materialize_fixed_rows(blocks, role)
            chk = support_checks(rows, meta, role, 0.5, True, check_additive_numeric=True)
            au = audit_support_chance(rows, meta)
            fixed_summary[role] = {
                "feasible": True, "n_blocks": len(blocks), "n_rows": len(rows), "ESS": chk["ESS"],
                "state_counts": chk["state_counts"], "speaker_rule": chk["speaker_rule"],
                "support_checks": chk, "nuisance_audit": au,
            }
            fixed_rows_store[role] = rows
            fixed_audit[role] = au
        # transfer lookup: source_train via each seed/q? canonical seed42 q=.5 plus all q seed42 to fixed roles, and fixed-role cross transfers
        fit_sets = {}; target_sets = {}
        if feasible_training:
            seed42 = seed_outputs["42"]
            for qi, q in enumerate(Q_GRID):
                conf = set(seed42["q_conflicts"][qi]["conflict_block_ids"])
                fit_sets[f"source_train_seed42_q{q}"] = materialize_training_rows(train_blocks, "source_train", conf)
        for role in FIXED_ROLES:
            if role in fixed_rows_store:
                fit_sets[f"{role}_fixed"] = fixed_rows_store[role]
                target_sets[f"{role}_fixed"] = fixed_rows_store[role]
        # avoid huge cross product: source_train seed42 all q vs fixed roles + fixed role pairs (ordered)
        transfer_targets = {f"{r}_fixed": fixed_rows_store[r] for r in FIXED_ROLES if r in fixed_rows_store}
        transfer_fit = {k: v for k, v in fit_sets.items() if k.startswith("source_train_")}
        transfer_fit.update({f"{r}_fixed": fixed_rows_store[r] for r in FIXED_ROLES if r in fixed_rows_store})
        transfer_all = transfer_summary(transfer_fit, transfer_targets, meta) if transfer_targets else {"n_ordered_pairs": 0, "max_deviation_by_cue": {}, "material_transfer_flags": []}
        # dedicated fixed-role cross transfer (fit fixed role -> other fixed roles)
        fixed_cross = transfer_summary({f"{r}_fixed": fixed_rows_store[r] for r in FIXED_ROLES if r in fixed_rows_store},
                                       {f"{r}_fixed": fixed_rows_store[r] for r in FIXED_ROLES if r in fixed_rows_store}, meta)
        # seed42 q=.5 transfer detail to fixed roles
        seed42_q05_transfer = {}
        if feasible_training:
            fit05 = fit_sets.get("source_train_seed42_q0.5")
            if fit05:
                seed42_q05_transfer = transfer_summary({"source_train_seed42_q0.5": fit05}, transfer_targets, meta)
        # private manifest content (rows for fixed; compact seed assignments for training)
        manifests_private["designs"][design] = {
            "design": design, "label": DESIGN_LABELS[design],
            "blocks_by_role": {role: design_blocks[role] for role in ROLES},
            "training": {
                "feasible": feasible_training, "B_train": B_train, "q_grid": Q_GRID,
                "training_block_ids": [b["block_id"] for b in train_blocks] if feasible_training else [],
                "excluded_block_ids": excluded if feasible_training else [],
                "row_generation_rule": "Type A block -> states (E,S) in {(0,0),(1,1)}; type B block -> {(0,1),(1,0)}; 4 speaker x emotion cells per state; each recording appears twice per q; rows N=8*B_train; uniform weight 1/N.",
                "seed_assignments": {str(s): {k: v for k, v in seed_outputs[str(s)].items()} for s in SEEDS} if feasible_training else {},
                "seed42_nuisance_audit": train_audit_seed42 if feasible_training else {},
            },
            "fixed": {role: {"blocks": sorted(design_blocks[role], key=lambda b: b["block_id"]), "rows": fixed_rows_store.get(role, []),
                             "row_count": len(fixed_rows_store.get(role, []))} for role in FIXED_ROLES},
        }
        manifest_summary[design] = {
            "label": DESIGN_LABELS[design],
            "training": {k: v for k, v in training_summary.items() if k not in ("excluded_block_ids", "training_block_ids", "seed42_nuisance_audit")},
            "training_assignment_hashes": {str(s): seed_outputs[str(s)]["assignment_hash"] for s in SEEDS} if feasible_training else {},
            "training_imbalance_achieved": {str(s): {q: {kk: seed_outputs[str(s)]["imbalance_by_q"][str(q)][kk] for kk in ["speaker_tv_imbalance", "speaker_max_abs_proportion_diff", "emotion_tv_imbalance", "emotion_max_abs_proportion_diff"]} for q in [0.1, 0.25, 0.5, 0.75, 0.9]} for s in SEEDS} if feasible_training else {},
            "training_imbalance_objective": {str(s): {"initial": seed_outputs[str(s)]["initial_imbalance_objective"], "achieved": seed_outputs[str(s)]["achieved_imbalance_objective"]} for s in SEEDS} if feasible_training else {},
            "fixed": {role: {k: v for k, v in fixed_summary[role].items() if k not in ("support_checks", "nuisance_audit")} | {"support_checks": fixed_summary[role].get("support_checks"), "nuisance_audit": fixed_summary[role].get("nuisance_audit")} for role in FIXED_ROLES},
            "transfer_audit": {"all_fit_to_targets": transfer_all, "fixed_role_cross": fixed_cross, "seed42_q05_to_fixed": seed42_q05_transfer},
        }
        write_json(os.path.join(PRIVATE, f"manifest_{design}_private_v1.json"), manifests_private["designs"][design])
        print(f"manifests {design}: B_train={B_train} fixed_roles={[r for r in FIXED_ROLES if fixed_summary[r].get('feasible')]}")

    # write private manifests: nuisance audit and block pool/receipts
    write_json(os.path.join(PRIVATE, "nuisance_audit_a3_9b_private_v1.json"), {
        "primary_20block": audit3b_primary, "xx_20block": audit3b_xx, "common_eval": audit3b_eval})
    write_json(os.path.join(PRIVATE, "design_blocks_private_v1.json"), {
        "designs": {d: {r: {"blocks": block_lists[d][r], "result": design_results[d][r]} for r in ROLES} for d in DESIGNS}})

    # audit new manifolds all seeds summary (key nuisance cues; detailed seed42 already in summary)
    new_nuisance_summary = {}
    for design in DESIGNS:
        # training seed42 detailed exists; aggregate flags across all seeds from stored manifests? recompute via manifest rows compact
        design_blocks = block_lists[design]
        M = len(design_blocks["source_train"]); B_train = 20 * (M // 20)
        if B_train < 20:
            new_nuisance_summary[design] = {"training_feasible": False}
            continue
        train_blocks = select_training_blocks(design_blocks["source_train"], B_train)
        seed_flags = {}; max_dev = {}
        # use cached seed assignments from manifest private
        mp = json.load(open(os.path.join(PRIVATE, f"manifest_{design}_private_v1.json")))
        for s in SEEDS:
            so = mp["training"]["seed_assignments"][str(s)]
            seed_flags[str(s)] = {}
            for qi, q in enumerate(Q_GRID):
                conf = set(so["q_conflicts"][qi]["conflict_block_ids"])
                rows = materialize_training_rows(train_blocks, "source_train", conf)
                au = audit_support_chance(rows, meta)
                fl = []
                for group, cues in [("sentence_intensity_nuisance", ["same_sentence", "same_intensity", "sentence_pair", "intensity_pair"])]:
                    for cue in cues:
                        rec = au["groups"][group][cue]
                        if rec["flags"]["material_chance_deviation"]:
                            fl.append(cue)
                seed_flags[str(s)][str(q)] = fl
        new_nuisance_summary[design] = {
            "training_seed_material_nuisance_flags": seed_flags,
            "fixed": {role: {cue: {k: rec["flags"][k] for k in ["material_chance_deviation", "lobo_balanced_accuracy_deviation_ge_0.05", "lobo_nll_improvement_ge_0.02"]}
                             | {"lobo_balanced_accuracy": rec["lobo_metrics"]["balanced_accuracy"], "lobo_nll": rec["lobo_metrics"]["nll"],
                                "support_balanced_accuracy": rec["support_metrics"]["balanced_accuracy"], "support_nll": rec["support_metrics"]["nll"]}
                             for cue, rec in manifest_summary[design]["fixed"].get(role, {}).get("nuisance_audit", {}).get("groups", {}).get("sentence_intensity_nuisance", {}).items()}
                      for role in FIXED_ROLES if manifest_summary[design]["fixed"].get(role, {}).get("feasible")},
        }

    # infeasible constraints / limitations explicit
    infeasible = {
        "strict_all_eight_same_sentence": "A3-9B unchanged: only sentence IEO has nonzero blocks (31/8/7/9); all other sentence tokens 0; strict all8 same sentence is not among slot-sentence designs.",
        "xx_slot_sentence_A_equals_B": "Under XX intensity each cell-sentence clip count is 1 (all 1945/435/467/624 records unique cell-sentence), so a block with video sentence A == audio sentence B would require two distinct XX recordings of same sentence in each cell: zero right-hand-side feasibility, excluded explicitly; only A != B variables exist (0 same-sentence variables).",
        "non_xx_same_intensity": "A3-9B strict same-intensity: only XX has feasible blocks (221/49/54/72); HI/LO/MD zero.",
        "slot_sentence_training_q_grid": {d: {"source_train_pool_blocks": design_results[d]["source_train"]["n_blocks"],
                                                 "B_train_multiple20": 20 * (design_results[d]["source_train"]["n_blocks"] // 20),
                                                 "feasible_training": 20 * (design_results[d]["source_train"]["n_blocks"] // 20) >= 20,
                                                 "excluded_remainder_blocks": design_results[d]["source_train"]["n_blocks"] % 20} for d in DESIGNS},
    }

    # private manifest hashes
    manifest_hash_files = sorted([f for f in os.listdir(PRIVATE) if f.endswith(".json")])
    manifest_hashes = {f: {"sha256": sha_file(os.path.join(PRIVATE, f)), "bytes": os.path.getsize(os.path.join(PRIVATE, f)),
                           "label": f"private:paper_a-a3_9b_r/{f}"} for f in manifest_hash_files}
    # final checks
    old_hashes_after = preserved_a3_9b_hashes()
    checks = {
        "spec_pin": spec_sha == sha_file(SPEC_PATH),
        "a3_9b_preserved_unchanged": old_hashes_before == old_hashes_after,
        "inputs_pins": sha_file(MANIFEST_PATH) == PIN_MANIFEST,
        "all_design_blocks_valid": all(design_results[d][r]["block_validation"]["ok"] for d in DESIGNS for r in ROLES),
        "all_design_roles_nonempty": all(design_results[d][r]["n_blocks"] > 0 for d in DESIGNS for r in ROLES),
        "all_training_feasible_and_manifest_checks": all(isinstance(manifest_summary[d]["training"].get("all_seed_nested_and_manifest_checks"), bool)
                                                         and manifest_summary[d]["training"]["all_seed_nested_and_manifest_checks"]
                                                         and manifest_summary[d]["training"].get("q_grid_divisible", False)
                                                         for d in DESIGNS),
        "all_fixed_roles_feasible": all(manifest_summary[d]["fixed"][r].get("feasible", False) for d in DESIGNS for r in FIXED_ROLES),
        "no_neural_training_or_scoring": True,
    }
    receipt = {
        "schema_version": "paper_a_a3_9b_r_construction_receipt_v1",
        "status": "A3_9B_R_CONSTRUCTION_VERIFIED" if all(checks.values()) else "A3_9B_R_CONSTRUCTION_FAILED",
        "date": "2026-12-27", "starting_head": "4d18b2d6fc1796fb6564d08712da4151ed57e208",
        "branch": "codex/acmmm-audit", "spec_sha256": spec_sha, "seeds": SEEDS,
        "pins": {"role_manifest_sha256": PIN_MANIFEST, "synib_pin": PIN_SYNIB, "synib_dataloader_sha256": PIN_DATALOADER},
        "checks": checks, "inventory": inv_summary, "a3_9b_preserved_hashes": old_hashes_after,
        "manifest_hashes": manifest_hashes,
        "nuisance_audit_a3_9b_primary_20block": audit3b_primary,
        "nuisance_audit_a3_9b_xx_20block": audit3b_xx,
        "nuisance_audit_a3_9b_common_eval": audit3b_eval,
        "designs": {d: {r: design_results[d][r] for r in ROLES} for d in DESIGNS},
        "manifests": manifest_summary,
        "new_construction_nuisance_summary": new_nuisance_summary,
        "infeasible_constraints": infeasible,
        "limitations": {
            "no_training_scoring_probes": True,
            "slot_sentence_milp_bounds": "New slot-sentence designs use exact resource-capacity MILP variables (unordered distinct A,B and A=B self variables) with LP relaxation upper bounds and time-limited MILP (15s/role) feasible/dual bounds separately from independent scarcity-greedy feasible lower bounds; optimality_proven recorded per role and not silently claimed when false.",
            "excluded_training_remainder": "Training uses B_train=20*floor(M/20) blocks to satisfy exact q-grid divisibility and equal row budgets; excluded remainder block IDs are recorded per design and fixed roles use all eligible controlled blocks.",
            "historical_exposure": "Cached CREMA-D features were historically exposed; construction feasibility only.",
            "nuisance_audit_chance_baseline": "Corrected audit compares sentence/intensity cues to exact chance balanced accuracy 0.5 and NLL ln2, independently of speaker-rule accuracy; flags are descriptive material deviations, not causal claims.",
        },
        "elapsed_s": None, "cpu_s": None,
    }
    receipt["cpu_s"] = time.process_time() - c0
    receipt["elapsed_s"] = time.time() - t0
    write_json(OUT_RECEIPT, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks, "elapsed_s": receipt["elapsed_s"], "cpu_s": receipt["cpu_s"]}, indent=2))


if __name__ == "__main__":
    main()
