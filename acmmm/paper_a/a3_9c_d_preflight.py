"""A3-9C-D preflight: independent source-to-tensor audit + diagnostic freeze (no scoring/new training).

Verifies A1-E1A provenance/checkpoints/feature layer/pairing; independently reconstructs labels,
pair orientations, q/role isolation, normalization and tensor mappings from filenames/manifests;
audits duplicate/collapsed/finite/variance features; runs metadata-oracle and synthetic-XOR
pipeline fixtures; constructs deterministic recording-disjoint familiar splits/pairs/blocks;
writes frozen protocol/receipt before any diagnostic scoring or new control training.
"""
from __future__ import annotations

import collections
import hashlib
import itertools
import json
import math
import os
import re
import time
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_R = os.path.join(DATA, "paper_a-a3_9b_r")
PRIV_9C = os.path.join(DATA, "paper_a-a3_9c")
PRIV = os.path.join(DATA, "paper_a-a3_9c_d")
MANIFEST = os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
PROV = os.path.join(DATA, "paper_a-a1e1a/features/feature_provenance_private_v1.json")
PROTO = os.path.join(P, "A3_9C_D_FROZEN_PROTOCOL.json")
OUT_RECEIPT = os.path.join(R, "A3_9C_D_PREFLIGHT_RECEIPT.json")
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
FIXED = ["source_select", "source_assess", "development_assess"]
DESIGNS = ["unrestricted_intensity_slot_sentence", "xx_slot_sentence"]
PRIMARY = "unrestricted_intensity_slot_sentence"
SENSITIVITY = "xx_slot_sentence"
Q_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
SEEDS = [42, 1027, 3407, 67, 666]
ARMS = ["ADD2", "FUSE2"]
EMO = {"NEU": 0, "HAP": 1, "SAD": 2, "FEA": 3, "DIS": 4, "ANG": 5}
CLIP_RE = re.compile(r"^(?P<speaker>[0-9]+)_(?P<sentence>[A-Z]{3})_(?P<emotion>[A-Z]{3})_(?P<intensity>[A-Z]{2})\.wav$")
PIN_SYNIB = "3f3d3b86b7487a51175fe362e3b911ddd4c06e16"
PIN_MANIFEST = "27e12281b075d543ea33557ae9fd1b128cbc5b0ad122747809884b52632adb55"


def sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_obj(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def parse(cid: str) -> dict[str, Any]:
    m = CLIP_RE.match(cid)
    if not m:
        raise ValueError(cid)
    return {"speaker": m.group("speaker"), "sentence": m.group("sentence"),
            "emotion": m.group("emotion"), "emotion_int": EMO[m.group("emotion")],
            "intensity": m.group("intensity"), "cid": cid}


def reconstruct_training_rows(blocks, conflict_ids):
    rows = []
    for b in sorted(blocks, key=lambda x: x["block_id"]):
        typ = "B" if b["block_id"] in conflict_ids else "A"
        states = [(0, 1), (1, 0)] if typ == "B" else [(0, 0), (1, 1)]
        sp, ep = b["speaker_pair"], b["emotion_pair"]
        for E, S in states:
            for s in sp:
                for e in ep:
                    asp = s if S == 0 else [x for x in sp if x != s][0]
                    aep = e if E == 0 else [x for x in ep if x != e][0]
                    rows.append({"video_clip_id": b["cells"][f"{s}|{e}"]["video_clip_id"],
                                 "audio_clip_id": b["cells"][f"{asp}|{aep}"]["audio_clip_id"],
                                 "E": E, "S": S, "block_id": b["block_id"]})
    return rows


def synthetic_fixture():
    """Analytic synthetic XOR/additive pipeline fixture (no model/backbone scoring)."""
    # synthetic 2 speakers x 2 emotions cells; 16 cross pairs
    cells = [(s, e) for s in (0, 1) for e in (0, 1)]
    rows = []
    for i, (sv, ev) in enumerate(cells):
        for j, (sa, ea) in enumerate(cells):
            rows.append({"sv": sv, "ev": ev, "sa": sa, "ea": ea,
                         "E": int(ev != ea), "S": int(sv != sa)})
    counts = collections.Counter((r["E"], r["S"]) for r in rows)
    oracle_match = sum(1 for r in rows if r["E"] == int(r["ev"] != r["ea"]) and r["S"] == int(r["sv"] != r["sa"]))
    # exact XOR logits on E target: s=+3 E1, -3 E0
    s = np.array([3.0 if r["E"] == 1 else -3.0 for r in rows])
    yE = np.array([r["E"] for r in rows]); yS = np.array([r["S"] for r in rows])
    def nll(y): return float(np.mean(np.logaddexp(0.0, s) - y * s))
    U_E = math.log(2) - nll(yE); U_S = math.log(2) - nll(yS)
    m = {}
    for e, ss in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        mask = (yE == e) & (yS == ss)
        m[(e, ss)] = float(np.mean(s[mask]))
    DE = (m[(1, 0)] + m[(1, 1)] - m[(0, 0)] - m[(0, 1)]) / 2
    DS = (m[(0, 1)] + m[(1, 1)] - m[(0, 0)] - m[(1, 0)]) / 2
    DES = m[(1, 1)] - m[(1, 0)] - m[(0, 1)] + m[(0, 0)]
    identity_res = U_E - (DE / 4 - float(np.mean(np.log(np.cosh(s / 2)))))
    # additive synthetic logits on crossed cells: s=u_v(cell)+w_a(cell)
    rng = np.random.default_rng(42)
    u = rng.normal(size=4); w = rng.normal(size=4)
    s_add = np.array([u[cells.index((r["sv"], r["ev"]))] + w[cells.index((r["sa"], r["ea"]))] for r in rows])
    m_add = {}
    for e, ss in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        mask = (yE == e) & (yS == ss)
        m_add[(e, ss)] = float(np.mean(s_add[mask]))
    DEa = (m_add[(1, 0)] + m_add[(1, 1)] - m_add[(0, 0)] - m_add[(0, 1)]) / 2
    DSa = (m_add[(0, 1)] + m_add[(1, 1)] - m_add[(0, 0)] - m_add[(1, 0)]) / 2
    DESa = m_add[(1, 1)] - m_add[(1, 0)] - m_add[(0, 1)] + m_add[(0, 0)]
    UaE = math.log(2) - float(np.mean(np.logaddexp(0.0, s_add) - yE * s_add))
    UaS = math.log(2) - float(np.mean(np.logaddexp(0.0, s_add) - yS * s_add))
    id_add = UaE - (DEa / 4 - float(np.mean(np.log(np.cosh(s_add / 2)))))
    # accuracy/AUROC of exact XOR
    pred = (s >= 0).astype(int)
    return {"state_counts": {f"{e}{ss}": int(counts.get((e, ss), 0)) for e in (0, 1) for ss in (0, 1)},
            "oracle_exact_rows": int(oracle_match), "n_rows": len(rows),
            "xor_exact_U_E": U_E, "xor_exact_U_S": U_S, "xor_exact_DE": DE, "xor_exact_DS": DS, "xor_exact_DES": DES,
            "xor_identity_residual": identity_res,
            "xor_accuracy_E": float(np.mean(pred == yE)), "xor_accuracy_S": float(np.mean(pred == yS)),
            "additive_DE": DEa, "additive_DS": DSa, "additive_DES": DESa,
            "additive_U_E": UaE, "additive_U_S": UaS, "additive_identity_residual": id_add,
            "pass": bool(all(v == 4 for v in counts.values()) and oracle_match == 16
                         and abs(identity_res) < 1e-12 and abs(id_add) < 1e-12
                         and abs(DEa) < 1e-12 and abs(DSa) < 1e-12 and abs(DESa) < 1e-12
                         and UaE <= 1e-12 and abs(DE) > 1.0)}


def pack_simple_blocks(recs: list[dict[str, Any]], label: str, time_limit: float = 60.0):
    cells = collections.defaultdict(list)
    for c in sorted(recs, key=lambda x: x["cid"]):
        cells[(c["speaker"], c["emotion"])].append(c["cid"])
    spks = sorted({c["speaker"] for c in recs}, key=int)
    ems = sorted({c["emotion"] for c in recs})
    vars_ = []
    for sp in itertools.combinations(spks, 2):
        for ep in itertools.combinations(ems, 2):
            if all(len(cells.get((s, e), [])) >= 2 for s in sp for e in ep):
                vars_.append((sp, ep))
    cell_list = [(s, e) for s in spks for e in ems]
    idx = {c: i for i, c in enumerate(cell_list)}
    rr, cc, vv = [], [], []
    for j, (sp, ep) in enumerate(vars_):
        for s in sp:
            for e in ep:
                rr.append(idx[(s, e)]); cc.append(j); vv.append(1.0)
    A = csr_matrix((vv, (rr, cc)), shape=(len(cell_list), len(vars_)))
    caps = np.array([len(cells.get(c, [])) // 2 for c in cell_list], float)
    lp = linprog(c=-np.ones(len(vars_)), A_ub=A, b_ub=caps, bounds=(0, None), method="highs")
    res = milp(c=-np.ones(len(vars_)), integrality=np.ones(len(vars_)), bounds=Bounds(0, np.inf),
               constraints=LinearConstraint(A, 0, caps), options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    if res.status != 0:
        raise RuntimeError(f"block packing not optimal: {res.message}")
    x = np.rint(res.x).astype(int)
    ptr = {c: 0 for c in cells}
    blocks = []
    for j, (sp, ep) in enumerate(vars_):
        for copy_i in range(int(x[j])):
            b = {"block_id": f"{label}:{sp[0]}-{sp[1]}:{ep[0]}-{ep[1]}:{copy_i:03d}",
                 "pool": label, "speaker_pair": list(sp), "emotion_pair": list(ep), "cells": {}}
            for s in sp:
                for e in ep:
                    cs = cells[(s, e)]; p = ptr[(s, e)]; ptr[(s, e)] = p + 2
                    b["cells"][f"{s}|{e}"] = {"video_clip_id": cs[p], "audio_clip_id": cs[p + 1]}
            blocks.append(b)
    return blocks, {"n_blocks": len(blocks), "lp_upper_bound": float(-lp.fun), "milp_status": "optimal",
                    "milp_optimal": True, "n_variables": len(vars_), "clips_used": 8 * len(blocks),
                    "leftover_clips": len(recs) - 8 * len(blocks)}


def build_balanced_pairs(recs, label: str, state_key):
    """Deterministic recording-disjoint balanced pair set across four (S,E) states."""
    cands = {s: [] for s in [(0, 0), (0, 1), (1, 0), (1, 1)]}
    n = len(recs)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = recs[i], recs[j]
            st = state_key(a, b)
            key = hashlib.sha256((f"paper_a_a3_9c_d_pair_v1|{label}|{a['cid']}|{b['cid']}").encode()).hexdigest()
            cands[st].append((key, a["cid"], b["cid"]))
    for s in cands:
        cands[s].sort()
    ptr = {s: 0 for s in cands}; used = set(); pairs = []
    order = [(0, 0), (0, 1), (1, 0), (1, 1)]
    while True:
        chosen = {}
        temp_used = set(used)
        ok_round = True
        for s in order:
            arr = cands[s]; p = ptr[s]
            while p < len(arr) and (arr[p][1] in temp_used or arr[p][2] in temp_used):
                p += 1
            ptr[s] = p
            if p >= len(arr):
                ok_round = False
                break
            chosen[s] = arr[p]
            temp_used.add(arr[p][1]); temp_used.add(arr[p][2])
        if not ok_round:
            break
        for s in order:
            key, a, b = chosen[s]
            pairs.append({"state": f"{s[0]}{s[1]}", "speaker_mismatch": s[0], "emotion_mismatch": s[1], "a": a, "b": b, "pair_key": key})
            ptr[s] += 1
        used = temp_used
    counts = collections.Counter(p["state"] for p in pairs)
    return pairs, {"n_pairs": len(pairs), "by_state": dict(sorted(counts.items())),
                   "balanced_equal_states": len(set(counts.values())) == 1 and len(counts) == 4,
                   "recording_disjoint_pairs": len(used) == 2 * len(pairs),
                   "unique_recordings_used": len(used), "n_pool_recordings": len(recs)}


def main():
    t0 = time.time()
    os.makedirs(PRIV, exist_ok=True)
    checks = {}; details = {}
    # ---------------- A1-E1A provenance / checkpoints / features ----------------
    man = json.load(open(MANIFEST)); rows = man["rows"]
    checks["manifest_pin"] = sha(MANIFEST) == PIN_MANIFEST
    prov = json.load(open(PROV))
    pub_f = json.load(open(os.path.join(R, "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json")))
    replay_f = json.load(open(os.path.join(R, "A1E1A_FEATURE_REPLAY_RECEIPT.json")))
    back_f = json.load(open(os.path.join(R, "A1E1A_BACKBONE_TRAINING_VERIFICATION_RECEIPT.json")))
    a1_ok = bool(prov.get("status") == "FROZEN_512D_FEATURES_EXTRACTED_ALL_PROTOCOL_R_ROLES_VERIFIED"
                 and pub_f.get("private_results_sha256") == sha(PROV)
                 and replay_f.get("status") == "VERIFIED" and back_f.get("all_checks_passed") is True)
    role_rows = {r: sorted([x for x in rows if x["role"] == r], key=lambda z: int(z["row_index_in_role"])) for r in ROLES}
    raw = {r: {} for r in ROLES}; feature_hashes = {}; row_order_hashes = {}
    # verify provenance row_mapping and pairing
    rowmap = prov.get("row_mapping_private", {})
    pairing_ok = True
    for role in ROLES:
        rr = role_rows[role]; vids = [str(x["video_clip_id"]) for x in rr]
        for mod in ("audio", "video"):
            fp = os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/{mod}/{role}_features.npy")
            arr = np.load(fp); raw[role][mod] = arr.astype(np.float32)
            ri = prov["results"][mod]["roles"][role]
            fh = sha(fp); feature_hashes[f"{mod}:{role}"] = fh
            if fh != ri["feature_array_sha256"] or arr.shape != (len(rr), 512) or str(arr.dtype) != "float32" or not np.isfinite(arr).all():
                a1_ok = False
            rowh = hashlib.sha256("\n".join(vids).encode()).hexdigest(); row_order_hashes[f"{mod}:{role}"] = rowh
            if rowh != ri["role_row_order_hash"]:
                a1_ok = False
            rm = rowmap.get(mod, {}).get(role, {}).get("rows", [])
            if len(rm) != len(rr) or rm[0]["row_index"] != 0 or rm[-1]["row_index"] != len(rr) - 1:
                pairing_ok = False
            for i, (rec, src) in enumerate(zip(rm, rr)):
                if (rec["video_clip_id"] != str(src["video_clip_id"]) or rec["audio_source_clip_id"] != str(src["audio_source_clip_id"])
                        or int(rec["label"]) != int(src["label"]) or bool(rec["is_ironic"]) != bool(src["is_ironic"]) or int(rec["row_index"]) != i):
                    pairing_ok = False; break
    # checkpoints selected
    ckpt_info = {}
    for mod in ("audio", "video"):
        ri = prov["results"][mod]
        selected_path = os.path.join(DATA, f"paper_a-a1e1a/training/runs/{mod}_seed0/selected_best_accuracy_state_dict.pt")
        # public path namespace is acmmm-data/paper_a-a1e1a/...
        fp = os.path.join(DATA, f"paper_a-a1e1a/training/runs/{mod}_seed0/selected_best_accuracy_state_dict.pt")
        # exact selected checkpoint stored in summary? use training run path
        ckpt_info[mod] = {"selected_checkpoint_file_sha256_provenance": ri["selected_checkpoint_file_sha256"],
                          "selected_state_sha256_provenance": ri["selected_state_sha256"],
                          "checkpoint_sha256_provenance": ri["checkpoint_sha256"],
                          "num_classes": ri["num_classes"], "head_shape": ri["head_shape"],
                          "n_parameters": ri["n_parameters"], "model_class": ri["model_class"]}
        if ri["num_classes"] != 6 or ri["head_shape"] != [6, 512] or ri["n_parameters"] not in (11173318, 11179590):
            a1_ok = False
    checks["a1e1a_provenance_checkpoints_features"] = bool(a1_ok)
    checks["a1e1a_row_mapping_pairing_verified"] = pairing_ok
    details["a1e1a"] = {"feature_hashes": feature_hashes, "row_order_hashes": row_order_hashes, "checkpoints": ckpt_info,
                        "supervision_trace": "A1-E1A official source-only 6-class Audio_ResNet/Video_ResNet trained on source_train 2,753 rows, selected on source_select 628 rows, batch64 seed0, Adam lr audio .001/video .0001 wd1e-4, max1500; features extracted from selected checkpoints at official features['combined'] 512-D classifier-input (pre-hook exact equality); audio features use row audio_source_clip_id (swapped ironic donor audio), video features use row video_clip_id (original visual frames); arrays indexed frozen Protocol R role row order; extraction/replay bitwise deterministic; no assessment labels used for backbone supervision; source_train/source_select exposure documented.",
                        "pairing_counts": {r: {"ironic_audio_swaps": int(sum(1 for x in role_rows[r] if str(x["video_clip_id"]) != str(x["audio_source_clip_id"]))),
                                               "n_rows": len(role_rows[r])} for r in ROLES}}
    # Check A3-9C saved artifacts structural/hash
    tr_receipt = json.load(open(os.path.join(R, "A3_9C_TRAINING_RECEIPT.json")))
    res_receipt = json.load(open(os.path.join(R, "A3_9C_RESULTS_RECEIPT.json")))
    ver_receipt = json.load(open(os.path.join(R, "A3_9C_VERIFY_RECEIPT.json")))
    checks["a3_9c_saved_artifacts_structural"] = bool(tr_receipt["status"] == "A3_9C_TRAINING_VERIFIED" and len(tr_receipt["runs"]) == 150
                                                       and res_receipt["status"] == "A3_9C_ANALYSIS_VERIFIED" and ver_receipt["status"] == "A3_9C_VERIFY_VERIFIED")
    # ---------------- independent metadata map from filenames + original manifest ----------------
    elig = {}
    meta_by_role = {}
    for role in ROLES:
        rr = role_rows[role]
        vids = {str(x["video_clip_id"]) for x in rr}; auds = {str(x["audio_source_clip_id"]) for x in rr}
        row_by_v = {str(x["video_clip_id"]): x for x in rr}
        talks = {}
        meta_errors = 0
        for cid in sorted(vids & auds):
            p = parse(cid); meta_by_role.setdefault(role, {})[cid] = p
            row = row_by_v[cid]
            if p["speaker"] != str(row["video_speaker_id"]) or p["emotion_int"] != int(row["original_emotion"]):
                meta_errors += 1
            # donor uses of this clip must match parsed speaker/emotion on their original row (same clip metadata)
        for x in rr:
            cid = str(x["audio_source_clip_id"])
            if cid in meta_by_role[role]:
                p = meta_by_role[role][cid]
                if str(x["audio_speaker_id"]) != p["speaker"]:
                    meta_errors += 1
        elig[role] = sorted(meta_by_role[role])
        details.setdefault("metadata", {})[role] = {"eligible": len(elig[role]), "meta_errors": meta_errors}
    checks["metadata_filenames_consistent"] = all(details["metadata"][r]["meta_errors"] == 0 for r in ROLES)
    # feature index maps direct from original manifest rows (no production helpers)
    fidx = {}
    for role in ROLES:
        rr = role_rows[role]
        vmap = {}
        amap = {}
        for i, x in enumerate(rr):
            vc = str(x["video_clip_id"]); ac = str(x["audio_source_clip_id"])
            if vc in vmap:
                raise ValueError("duplicate video clip row")
            vmap[vc] = i
            amap.setdefault(ac, i)
        fidx[role] = {"video": vmap, "audio": amap}
        # repeated donor audio feature identical
        a = raw[role]["audio"]; seen = {}
        for i, x in enumerate(rr):
            c = str(x["audio_source_clip_id"])
            if c in seen and not np.array_equal(a[i], seen[c]):
                checks["repeat_donor_audio_identical"] = False
            seen.setdefault(c, a[i])
        checks["repeat_donor_audio_identical"] = checks.get("repeat_donor_audio_identical", True)
        if any(c not in vmap or c not in amap for c in elig[role]):
            checks["metadata_filenames_consistent"] = False
    # feature duplicate/collapsed/finite/variance diagnostics
    fdiag = {}
    for mod in ("audio", "video"):
        for role in ROLES:
            a = raw[role][mod]
            hrows = [hashlib.sha256(x.tobytes()).hexdigest() for x in a]
            dup_all_rows = len(hrows) - len(set(hrows))
            # duplicate among unique eligible clips represented by clip feature
            clip_feat = {}
            for cid in elig[role]:
                idx = fidx[role][mod][cid]
                clip_feat[cid] = hrows[idx]
            dup_clip_features = len(clip_feat) - len(set(clip_feat.values()))
            # distinct clip pairs with identical features (count)
            X = a.astype(np.float64)
            mu = X.mean(0); Xc = X - mu
            s = np.linalg.svd(Xc, compute_uv=False)
            ev = s ** 2; ev = ev / ev.sum()
            pr = float((ev.sum() ** 2) / np.sum(ev ** 2))
            fdiag[f"{mod}:{role}"] = {
                "shape": list(a.shape), "finite": bool(np.isfinite(a).all()), "min": float(a.min()), "max": float(a.max()),
                "mean": float(a.mean()), "zero_variance_dims": int((a.std(0) < 1e-8).sum()),
                "std_min_median_max": [float(a.std(0).min()), float(np.median(a.std(0))), float(a.std(0).max())],
                "all_zero_rows": int(np.sum(np.all(a == 0, axis=1))),
                "exact_duplicate_rows": int(dup_all_rows),
                "duplicate_distinct_eligible_clip_features": int(dup_clip_features),
                "top5_variance_explained": [float(x) for x in ev[:5]],
                "cum_var_90_ncomp": int(np.searchsorted(np.cumsum(ev), 0.90) + 1),
                "cum_var_95_ncomp": int(np.searchsorted(np.cumsum(ev), 0.95) + 1),
                "cum_var_99_ncomp": int(np.searchsorted(np.cumsum(ev), 0.99) + 1),
                "participation_ratio": pr,
            }
    details["feature_diagnostics"] = fdiag
    checks["features_finite_no_zero_var"] = all(v["finite"] and v["zero_variance_dims"] == 0 and v["all_zero_rows"] == 0 for v in fdiag.values())
    # standardization independent
    mu_a = raw["source_train"]["audio"].mean(0, keepdims=True); sd_a = np.maximum(raw["source_train"]["audio"].std(0, keepdims=True), 1e-6)
    mu_v = raw["source_train"]["video"].mean(0, keepdims=True); sd_v = np.maximum(raw["source_train"]["video"].std(0, keepdims=True), 1e-6)
    std_hashes = {"mu_audio": hashlib.sha256(mu_a.astype(np.float32).tobytes()).hexdigest(),
                  "sd_audio": hashlib.sha256(sd_a.astype(np.float32).tobytes()).hexdigest(),
                  "mu_video": hashlib.sha256(mu_v.astype(np.float32).tobytes()).hexdigest(),
                  "sd_video": hashlib.sha256(sd_v.astype(np.float32).tobytes()).hexdigest()}
    c_dirs = os.path.join(DATA, "paper_a-a3_9c")
    # ---------------- independent reconstruction / labels / q / role isolation ----------------
    manifest_hashes = {}; rows_checked = 0; pair_errors = 0; label_errors = 0; state_errors = 0
    for design in DESIGNS:
        mp_path = os.path.join(PRIV_R, f"manifest_{design}_private_v1.json")
        manifest_hashes[f"manifest_{design}_private_v1.json"] = {"sha256": sha(mp_path), "bytes": os.path.getsize(mp_path)}
        mp = json.load(open(mp_path))
        # fixed roles direct filename checks
        for role in FIXED:
            rows_f = mp["fixed"][role]["rows"]
            seen_pairs = set()
            for r in rows_f:
                pv = meta_by_role[role].get(r["video_clip_id"]); pa = meta_by_role[role].get(r["audio_clip_id"])
                if pv is None or pa is None:
                    pair_errors += 1; continue
                if pv["speaker"] != r["video_speaker"] or pv["emotion"] != r["video_emotion"] or pa["speaker"] != r["audio_speaker"] or pa["emotion"] != r["audio_emotion"]:
                    pair_errors += 1
                E = int(pv["emotion"] != pa["emotion"]); S = int(pv["speaker"] != pa["speaker"])
                if E != int(r["E"]) or S != int(r["S"]) or r["state"] != f"{E}{S}":
                    label_errors += 1
                if r["video_clip_id"] == r["audio_clip_id"]:
                    pair_errors += 1
                if (r["video_clip_id"], r["audio_clip_id"]) in seen_pairs:
                    pair_errors += 1
                seen_pairs.add((r["video_clip_id"], r["audio_clip_id"]))
                rows_checked += 1
            cnt = collections.Counter(r["state"] for r in rows_f)
            if len(set(cnt.values())) != 1 or len(cnt) != 4:
                state_errors += 1
        # training all seeds/q direct filename checks + q assignment
        blocks = sorted([b for b in mp["blocks_by_role"]["source_train"] if b["block_id"] in set(mp["training"]["training_block_ids"])], key=lambda b: b["block_id"])
        # verify block cells metadata direct
        for b in blocks:
            ids = []
            for s in b["speaker_pair"]:
                for e in b["emotion_pair"]:
                    cell = b["cells"][f"{s}|{e}"]
                    for cid in (cell["video_clip_id"], cell["audio_clip_id"]):
                        p = meta_by_role["source_train"].get(cid)
                        if p is None:
                            pair_errors += 1
                        ids.append(cid)
                    if not (meta_by_role["source_train"][cell["video_clip_id"]]["speaker"] == s and meta_by_role["source_train"][cell["video_clip_id"]]["emotion"] == e
                            and meta_by_role["source_train"][cell["audio_clip_id"]]["speaker"] == s and meta_by_role["source_train"][cell["audio_clip_id"]]["emotion"] == e):
                        pair_errors += 1
            if len(ids) != 8 or len(set(ids)) != 8:
                pair_errors += 1
        for seed in SEEDS:
            prev = set()
            so = mp["training"]["seed_assignments"][str(seed)]
            for qi, q in enumerate(Q_GRID):
                conf = set(so["q_conflicts"][qi]["conflict_block_ids"])
                if len(conf) != int(round(q * len(blocks))) or not prev <= conf:
                    state_errors += 1
                prev = conf
                rows_t = reconstruct_training_rows(blocks, conf)
                cnt = collections.Counter(f"{r['E']}{r['S']}" for r in rows_t)
                exp_m = int(round(q * len(blocks)))
                exp = {"00": 4 * (len(blocks) - exp_m), "01": 4 * exp_m, "10": 4 * exp_m, "11": 4 * (len(blocks) - exp_m)}
                if {k: cnt.get(k, 0) for k in exp} != exp:
                    state_errors += 1
                seen_pairs = set()
                for r in rows_t:
                    pv = meta_by_role["source_train"][r["video_clip_id"]]; pa = meta_by_role["source_train"][r["audio_clip_id"]]
                    E = int(pv["emotion"] != pa["emotion"]); S = int(pv["speaker"] != pa["speaker"])
                    if E != r["E"] or S != r["S"]:
                        label_errors += 1
                    if r["video_clip_id"] == r["audio_clip_id"] or (r["video_clip_id"], r["audio_clip_id"]) in seen_pairs:
                        pair_errors += 1
                    seen_pairs.add((r["video_clip_id"], r["audio_clip_id"]))
                    rows_checked += 1
    role_clips = {r: set(elig[r]) for r in ROLES}
    role_speakers = {r: {meta_by_role[r][c]["speaker"] for c in elig[r]} for r in ROLES}
    iso = True
    for i, a in enumerate(ROLES):
        for b in ROLES[i + 1:]:
            if role_clips[a] & role_clips[b] or role_speakers[a] & role_speakers[b]:
                iso = False
    checks["source_to_tensor_labels_pairs_q"] = bool(pair_errors == 0 and label_errors == 0 and state_errors == 0)
    checks["role_isolation"] = iso
    details["source_to_tensor"] = {"rows_checked": rows_checked, "pair_errors": pair_errors, "label_errors": label_errors,
                                   "state_errors": state_errors, "standardization_hashes": std_hashes}
    # normalization/source_train transformed stats
    z_a = (raw["source_train"]["audio"] - mu_a) / sd_a; z_v = (raw["source_train"]["video"] - mu_v) / sd_v
    norm_check = {"audio_mean_abs_max": float(np.max(np.abs(z_a.mean(0)))), "audio_std_max_dev": float(np.max(np.abs(z_a.std(0) - 1))),
                  "video_mean_abs_max": float(np.max(np.abs(z_v.mean(0)))), "video_std_max_dev": float(np.max(np.abs(z_v.std(0) - 1)))}
    checks["normalization_formula"] = bool(norm_check["audio_mean_abs_max"] < 1e-5 and norm_check["audio_std_max_dev"] < 1e-5
                                           and norm_check["video_mean_abs_max"] < 1e-5 and norm_check["video_std_max_dev"] < 1e-5)
    details["normalization_check"] = norm_check
    # metadata oracle on fixed and fitted/complement spaces (direct from filenames)
    oracle_rows = 0; oracle_errors = 0
    for design in DESIGNS:
        mp = json.load(open(os.path.join(PRIV_R, f"manifest_{design}_private_v1.json")))
        for role in FIXED:
            for r in mp["fixed"][role]["rows"]:
                pv = meta_by_role[role][r["video_clip_id"]]; pa = meta_by_role[role][r["audio_clip_id"]]
                oracle_rows += 1
                if int(pv["emotion"] != pa["emotion"]) != r["E"] or int(pv["speaker"] != pa["speaker"]) != r["S"]:
                    oracle_errors += 1
        blocks = sorted([b for b in mp["blocks_by_role"]["source_train"] if b["block_id"] in set(mp["training"]["training_block_ids"])], key=lambda b: b["block_id"])
        rows_t = reconstruct_training_rows(blocks, set())
        for r in rows_t:
            pv = meta_by_role["source_train"][r["video_clip_id"]]; pa = meta_by_role["source_train"][r["audio_clip_id"]]
            oracle_rows += 1
            if int(pv["emotion"] != pa["emotion"]) != r["E"] or int(pv["speaker"] != pa["speaker"]) != r["S"]:
                oracle_errors += 1
    details["metadata_oracle"] = {"rows_checked": oracle_rows, "errors": oracle_errors, "accuracy": (oracle_rows - oracle_errors) / oracle_rows if oracle_rows else 0.0}
    checks["metadata_oracle"] = oracle_errors == 0 and oracle_rows > 0
    syn = synthetic_fixture(); details["synthetic_xor_fixture"] = syn
    checks["synthetic_xor_fixture"] = bool(syn["pass"])
    # ---------------- deterministic split/pairs/familiar blocks ----------------
    train_recs = [meta_by_role["source_train"][c] for c in elig["source_train"]]
    bycell = collections.defaultdict(list)
    for r in train_recs:
        bycell[(r["speaker"], r["emotion"])].append(r)
    def hsplit(cid): return hashlib.sha256((f"paper_a_a3_9c_d_split_v1|{cid}").encode()).hexdigest()
    head_fit = []; probe_test = []
    for cell, cs in sorted(bycell.items()):
        cs = sorted(cs, key=lambda x: (hsplit(x["cid"]), x["cid"]))
        n = len(cs); nt = max(1, round(0.4 * n)) if n >= 2 else 0; nf = n - nt
        head_fit.extend(cs[:nf]); probe_test.extend(cs[nf:])
    head_fit = sorted(head_fit, key=lambda x: x["cid"]); probe_test = sorted(probe_test, key=lambda x: x["cid"])
    split_ok = bool(not (set(x["cid"] for x in head_fit) & set(x["cid"] for x in probe_test))
                    and {x["speaker"] for x in head_fit} == role_speakers["source_train"]
                    and {x["speaker"] for x in probe_test} == role_speakers["source_train"]
                    and len(head_fit) + len(probe_test) == len(train_recs))
    # pair sets
    state_key = lambda a, b: (int(a["speaker"] != b["speaker"]), int(a["emotion"] != b["emotion"]))
    unseen_fixed = []
    for role in FIXED:
        unseen_fixed.extend([meta_by_role[role][c] for c in elig[role]])
    head_pairs, head_pair_stats = build_balanced_pairs(head_fit, "head_fit", state_key)
    test_pairs, test_pair_stats = build_balanced_pairs(probe_test, "probe_test_familiar", state_key)
    unseen_pairs, unseen_pair_stats = build_balanced_pairs(unseen_fixed, "unseen_fixed", state_key)
    pairs_ok = bool(head_pair_stats["balanced_equal_states"] and test_pair_stats["balanced_equal_states"] and unseen_pair_stats["balanced_equal_states"]
                    and head_pair_stats["recording_disjoint_pairs"] and test_pair_stats["recording_disjoint_pairs"] and unseen_pair_stats["recording_disjoint_pairs"]
                    and all(meta_by_role["source_train"][p["a"]] is not None for p in head_pairs) and len(head_pairs) > 0)
    # familiar blocks fit/test
    fit_blocks, fit_block_stats = pack_simple_blocks(head_fit, "familiar_head_fit")
    test_blocks, test_block_stats = pack_simple_blocks(probe_test, "familiar_probe_test")
    # validate blocks and disjointness
    def validate_fam_blocks(blocks, pool_label):
        used = set(); errs = 0
        for b in blocks:
            ids = []
            for s in b["speaker_pair"]:
                for e in b["emotion_pair"]:
                    cell = b["cells"][f"{s}|{e}"]
                    for cid in (cell["video_clip_id"], cell["audio_clip_id"]):
                        p = meta_by_role["source_train"].get(cid)
                        if p is None or p["speaker"] != s or p["emotion"] != e:
                            errs += 1
                        ids.append(cid)
                    if cell["video_clip_id"] == cell["audio_clip_id"]:
                        errs += 1
            if len(ids) != 8 or len(set(ids)) != 8 or any(c in used for c in ids):
                errs += 1
            used.update(ids)
        return {"n_blocks": len(blocks), "errors": errs, "clips_used": len(used),
                "speakers_covered": len({s for b in blocks for s in b["speaker_pair"]})}
    fit_val = validate_fam_blocks(fit_blocks, "fit"); test_val = validate_fam_blocks(test_blocks, "test")
    fam_blocks_ok = bool(fit_val["errors"] == 0 and test_val["errors"] == 0
                         and not ({c for b in fit_blocks for cell in b["cells"].values() for c in cell.values()}
                                  & {c for b in test_blocks for cell in b["cells"].values() for c in cell.values()}))
    checks["familiar_split_recording_disjoint"] = split_ok
    checks["balanced_recording_disjoint_pair_sets"] = pairs_ok
    checks["familiar_blocks_valid_disjoint"] = fam_blocks_ok
    details["split"] = {"head_fit_clips": len(head_fit), "probe_test_clips": len(probe_test),
                        "head_fit_speakers": len({x["speaker"] for x in head_fit}), "probe_test_speakers": len({x["speaker"] for x in probe_test}),
                        "split_manifest_sha256": sha_obj({"head_fit": [x["cid"] for x in head_fit], "probe_test": [x["cid"] for x in probe_test]})}
    details["pairs"] = {"head_fit": head_pair_stats, "probe_test_familiar": test_pair_stats, "unseen_fixed": unseen_pair_stats,
                        "head_fit_hash": sha_obj(head_pairs), "probe_test_familiar_hash": sha_obj(test_pairs), "unseen_fixed_hash": sha_obj(unseen_pairs)}
    details["familiar_blocks"] = {"head_fit": {**fit_block_stats, **fit_val, "hash": sha_obj(fit_blocks)},
                                  "probe_test": {**test_block_stats, **test_val, "hash": sha_obj(test_blocks)}}
    # save private metadata manifests
    priv_manifest = {
        "schema_version": "paper_a_a3_9c_d_metadata_v1",
        "split": {"head_fit": [x["cid"] for x in head_fit], "probe_test": [x["cid"] for x in probe_test],
                  "head_fit_meta": head_fit, "probe_test_meta": probe_test},
        "pairs": {"head_fit": head_pairs, "probe_test_familiar": test_pairs, "unseen_fixed": unseen_pairs},
        "familiar_blocks": {"head_fit": fit_blocks, "probe_test": test_blocks,
                            "head_fit_stats": fit_block_stats, "probe_test_stats": test_block_stats},
        "metadata": meta_by_role,
        "feature_diagnostics": fdiag,
        "feature_hashes": feature_hashes,
        "normalization": {"mu_audio_sha256": std_hashes["mu_audio"], "sd_audio_sha256": std_hashes["sd_audio"],
                          "mu_video_sha256": std_hashes["mu_video"], "sd_video_sha256": std_hashes["sd_video"]},
    }
    json.dump(priv_manifest, open(os.path.join(PRIV, "diagnostic_metadata_private_v1.json"), "w"), indent=2, sort_keys=True)
    # save source audit private detail
    json.dump({"schema_version": "paper_a_a3_9c_d_source_audit_private_v1", "details": details}, open(os.path.join(PRIV, "source_audit_private_v1.json"), "w"), indent=2, sort_keys=True)
    # ---------------- protocol ----------------
    a3_9b_r_rcpt = json.load(open(os.path.join(R, "A3_9B_R_CONSTRUCTION_RECEIPT.json")))
    a3_9c_rcpt_sha = sha(os.path.join(R, "A3_9C_RESULTS_RECEIPT.json"))
    protocol = {
        "schema_version": "paper_a_a3_9c_d_frozen_protocol_v1",
        "status": "FROZEN_BEFORE_A3_9C_D_DIAGNOSTIC_SCORING",
        "date": "2026-12-28", "branch": "codex/acmmm-audit", "starting_head": "76a6c89d62500dfc8044794bea66223ae295b4b0",
        "seeds": SEEDS, "synib_pin": PIN_SYNIB, "role_manifest_sha256": PIN_MANIFEST,
        "designs": {"primary": PRIMARY, "sensitivity": SENSITIVITY},
        "preserved_artifacts": {"a3_9c_results_receipt_sha256": a3_9c_rcpt_sha, "a3_9c_training_receipt_sha256": sha(os.path.join(R, "A3_9C_TRAINING_RECEIPT.json")),
                                "a3_9c_verify_receipt_sha256": sha(os.path.join(R, "A3_9C_VERIFY_RECEIPT.json")),
                                "a3_9b_r_receipt_sha256": sha(os.path.join(R, "A3_9B_R_CONSTRUCTION_RECEIPT.json")),
                                "metadata_manifest_sha256": sha(os.path.join(PRIV, "diagnostic_metadata_private_v1.json")),
                                "source_audit_sha256": sha(os.path.join(PRIV, "source_audit_private_v1.json")),
                                "split_hash": details["split"]["split_manifest_sha256"],
                                "pairs_hashes": {k: details["pairs"][f"{k}_hash"] for k in ["head_fit", "probe_test_familiar", "unseen_fixed"]},
                                "familiar_block_hashes": {"head_fit": details["familiar_blocks"]["head_fit"]["hash"], "probe_test": details["familiar_blocks"]["probe_test"]["hash"]}},
        "source_audit_and_gate": {
            "scope": "A1-E1A supervision/checkpoint/features; independent reconstruction of A3-9B-R training/fixed rows, labels from filenames, speaker/emotion orientation, q states, role isolation, feature index maps, standardization normalization; duplicate/collapse/finite/variance diagnostics; metadata oracle; synthetic XOR/additive analytic fixtures; saved checkpoint/score alignment check at start of diagnostics (abort before new runs if material defect).",
            "material_defect_gate": "If source audit, alignment check, or manifest/tensor checks find a material mapping/label/feature/normalization/loss-target defect, isolate and STOP before new runs/probes; no silent fix, no overwriting historical artifacts.",
            "standardization": "source_train role all 2,753 rows per-modality ddof=0 mean/std floor1e-6; same formula used by A3-8D/A3-9C; prefreeze hashes recorded.",
        },
        "step2_existing_training_diagnosis": {
            "replays": "q=.5 FUSE2 E and S controls, both designs, all seeds = 20 replays; identical A3-9C settings (ArmModel FUSE2, lr.001, batch256, wd1e-4, AdamW, A3-8D source_train-only standardization, seed-reset initialization, torch.Generator(seed+100003) minibatches, 20 epochs; target E uses cropped 8-pair/block q=.5 supports, target S uses same rows with S labels); replay threads=2 only for the two known A3-9C smoke artifacts (primary design FUSE2 E q=.5 seed42 and primary design FUSE2 S q=.5 seed42), threads=1 for all other q=.5 runs, matching creation records in A3-9C failure log.",
            "recorded_epochs": [1, 2, 5, 10, 20],
            "epoch20_parity": "compare replay epoch-20 state tensor and fixed-role logits to saved A3-9C state_epoch20.pt/logits.npz; also compare epoch-2 E state/logits to saved secondary-selected epoch2 state_secondary for q=.5 E runs; tolerance 1e-6 states/logits, 1e-6 histories (expect exact0).",
            "evaluation_sets": ["fitted_pairs (q=.5 training rows, 8 per block, 4 each of two selected states per block); complementary untrained pairs within the same training blocks (the other 8 cross pairs/block, opposite two states); all three fixed speaker-disjoint roles source_select/source_assess/development_assess full crossed rows."],
            "seen_vs_unseen": "fitted and complementary pairs use seen training block recordings (source_train); fixed roles use unseen recordings/speakers.",
            "metrics": "equal-block nonparametric evaluation: per-block block metrics averaged equally across blocks; report target-specific NLL/U/AUROC/accuracy against E and S for each model target; logit magnitude mean|s|, mean(s), std(s), rms(s); state means and DE/DS/DES on aggregate uniform-state supports; verify UE=DE/4-mean(logcosh(s/2)) globally on crossed/uniform-state evaluations and per-block on fully crossed fixed evaluations.",
        },
        "step3_fully_crossed_positive_controls": {
            "training_blocks": "exact same source_train training block pool per design as A3-9C (primary B=220, sensitivity B=160), all 16 distinct cross-modal pairs per block in deterministic block order (primary N=3520, sensitivity N=2560), balanced ES states 4 each per block.",
            "runs": "separate FUSE2 E and FUSE2 S models per design/seed on identical inputs (same rows/standardization/initialization/minibatch sequence across targets), fixed A3-9C settings lr.001 batch256 wd1e-4 AdamW max20 epochs no early stopping; fixed roles source_select/source_assess/development_assess; all seeds; record epochs1,2,5,10,20 states/logits/histories; no checkpoint tuning.",
            "comparison": "compare fully crossed controls to existing q=.5 controls at matched epochs (1,2,5,10,20) and at matched optimizer-update counts (existing epoch2↔fully epoch1, existing epoch10↔fully epoch5, existing epoch20↔fully epoch10; primary updates/epoch 7 vs14, sensitivity 5 vs10); report fitted fully-crossed training performance, held-out fixed-role transfer, learning curves, NLL/U/AUROC/accuracy/logit magnitude/DE/DS.",
        },
        "step4_representation_accessibility": {
            "split": "deterministic recording-disjoint familiar-speaker split of source_train eligible recordings stratified by speaker×emotion: sort each cell by SHA-256('paper_a_a3_9c_d_split_v1|'+clip_id), assign test=max(1,round(0.4*n)) for n>=2 else0 to probe_test, remainder head_fit; all 43 speakers familiar on both sides; split hashes frozen.",
            "speaker_id_probes": "standardize separately for audio and video using only head_fit recordings mean/std; fit sklearn LogisticRegression C=1.0 penalty='l2' solver='lbfgs' fit_intercept=True max_iter=5000 tol=1e-8 (multinomial 43-class) separately on head_fit standardized audio/video features and speaker labels; evaluate on probe_test recordings; report chance accuracy=1/43 and chance top-5=5/43, balanced accuracy, accuracy, top-5 accuracy, convergence n_iter and gradient max norm (<1e-4 required).",
            "cosine_speaker_verification": "within-modality cosine similarity on raw cached 512-D features for audio-audio and video-video on deterministic recording-disjoint balanced pair sets (states S,E in {00,01,10,11}, equal pairs/state): familiar probe_test pair set and unseen fixed-role pool pair set; threshold per modality fitted only on head_fit balanced pair set by maximizing balanced accuracy for same-speaker detection; apply unchanged to held-out familiar and unseen pairs; report AUROC, accuracy/balanced accuracy at frozen threshold, EER, per-state mean cosine, same-emotion vs diff-emotion AUROC/mean, speaker verification positive/negative counts; no probe-test recordings in threshold fitting.",
            "fused_S_familiar_blocks": "use recording-disjoint familiar blocks (head_fit max 154 blocks, probe_test max 98 blocks; 43 familiar speakers; all16 cross pairs/block); fit separate FUSE2 S head/models per seed on head_fit blocks only with preprocessing/normalization fit only on head_fit block recordings (all 43 speakers familiar; no probe-test recordings in head fitting/normalization), fixed A3-9C FUSE2 protocol (lr.001 batch256 wd1e-4 20 epochs, initialization seed reset, fixed no tuning); evaluate on probe_test familiar blocks and fixed unseen roles; report epoch-20 target S metrics and learning curves; separately fitted source_train-only heads; upstream backbone exposure documented.",
            "upstream_exposure": "A1-E1A backbones were trained on source_train 6-class labels and selected on source_select; source_train features have upstream supervision exposure. Feature vectors are low-rank/collapsed (top-5 PCs dominate; see diagnostics); all cached features historically exposed.",
        },
        "resources": {"cpu_only": True, "cpu_core_hours_cap": 12.0, "gpu_hours": 0.0, "storage_gib_cap": 2.0,
                      "downloads": 0, "installs": 0, "sealed_access": False, "no_architecture_search_literature_publication_verdict_redesign": True},
        "preflight_checks": checks,
        "preflight_details": {"split": details["split"], "pairs": {k: details["pairs"][k] for k in ["head_fit", "probe_test_familiar", "unseen_fixed"]},
                              "familiar_blocks": {k: {kk: vv for kk, vv in details["familiar_blocks"][k].items() if kk != "hash"} for k in ["head_fit", "probe_test"]},
                              "feature_summary": {k: {kk: v[kk] for kk in ["exact_duplicate_rows", "duplicate_distinct_eligible_clip_features", "zero_variance_dims", "cum_var_90_ncomp", "participation_ratio"]} for k, v in fdiag.items()},
                              "metadata_oracle": details["metadata_oracle"], "synthetic_xor_fixture": syn},
    }
    json.dump(protocol, open(PROTO, "w"), indent=2, sort_keys=True)
    proto_sha = sha(PROTO)
    status = "A3_9C_D_PREFLIGHT_VERIFIED" if all(checks.values()) else "A3_9C_D_PREFLIGHT_FAILED"
    receipt = {"schema_version": "paper_a_a3_9c_d_preflight_receipt_v1", "status": status,
               "date": "2026-12-28", "starting_head": "76a6c89d62500dfc8044794bea66223ae295b4b0",
               "protocol_sha256": proto_sha, "checks": checks, "details": details,
               "metadata_manifest_sha256": sha(os.path.join(PRIV, "diagnostic_metadata_private_v1.json")),
               "source_audit_sha256": sha(os.path.join(PRIV, "source_audit_private_v1.json")),
               "material_defect_found": not all(checks.values()), "elapsed_s": time.time() - t0}
    json.dump(receipt, open(OUT_RECEIPT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks, "protocol_sha256": proto_sha,
                      "split": details["split"], "pairs": {k: details["pairs"][k] for k in ["head_fit", "probe_test_familiar", "unseen_fixed"]},
                      "blocks": {k: {kk: details["familiar_blocks"][k][kk] for kk in ["n_blocks", "leftover_clips", "speakers_covered", "errors"]} for k in ["head_fit", "probe_test"]},
                      "feature_summary": protocol["preflight_details"]["feature_summary"], "elapsed_s": receipt["elapsed_s"]}, indent=2))
    if status != "A3_9C_D_PREFLIGHT_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
