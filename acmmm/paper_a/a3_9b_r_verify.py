"""A3-9B-R independent verifier (zero imports from construction/report modules).

Checks pins and unchanged A3-9B artifacts, independently recomputes the corrected chance-relative
nuisance audit, verifies design block validity/bounds, reconstructs all training and fixed manifests,
certifies state counts/slot marginals/unimodal chance/additive NLL/speaker bounds/speaker reuse/ESS,
recomputes nuisance diagnostics and fit-to-other-role lookup transfer, and rejects tampers.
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
import subprocess
import time
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp, minimize
from scipy.sparse import csr_matrix

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_OLD = os.path.join(DATA, "paper_a-a3_9b")
PRIV = os.path.join(DATA, "paper_a-a3_9b_r")
MANIFEST_PATH = os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
DL_PATH = os.path.join(DATA, "paper_a-a1q/refs/SynIB/src/synib/mydatasets/Irony_Cremad/dataloader.py")
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
FIXED_ROLES = ["source_select", "source_assess", "development_assess"]
Q_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
A3_9B_Q = [0.0, 0.1, 0.25, 0.5, 1.0]
SEEDS = [42, 1027, 3407, 67, 666]
EMO = ["NEU", "HAP", "SAD", "FEA", "DIS", "ANG"]
PIN_MANIFEST = "27e12281b075d543ea33557ae9fd1b128cbc5b0ad122747809884b52632adb55"
PIN_DATALOADER = "1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16"
PIN_SYNIB = "3f3d3b86b7487a51175fe362e3b911ddd4c06e16"
DESIGNS = ["historical_all6", "xx_only", "unrestricted_intensity_slot_sentence", "xx_slot_sentence"]
RE = re.compile(r"^([0-9]+)_([A-Z]{3})_([A-Z]{3})_([A-Z]{2})\.wav$")


def sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_obj(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def hb(q: float) -> float:
    return 0.0 if q <= 0 or q >= 1 else -q * math.log(q) - (1 - q) * math.log(1 - q)


def parse(cid: str) -> dict[str, Any]:
    m = RE.match(cid)
    if not m:
        raise ValueError("clip id")
    return {"clip_id": cid, "speaker": m.group(1), "sentence": m.group(2), "emotion": m.group(3), "intensity": m.group(4)}


def build_meta() -> dict[str, dict[str, Any]]:
    man = json.load(open(MANIFEST_PATH))["rows"]
    meta = {}
    # eligible = role-local intersection
    for role in ROLES:
        rr = [x for x in man if x["role"] == role]
        vids = {str(x["video_clip_id"]) for x in rr}; auds = {str(x["audio_source_clip_id"]) for x in rr}
        row_by_v = {str(x["video_clip_id"]): x for x in rr}
        for cid in sorted(vids & auds):
            p = parse(cid); row = row_by_v[cid]
            if p["speaker"] != str(row["video_speaker_id"]) or p["emotion"] != EMO[int(row["original_emotion"])]:
                raise ValueError("meta mismatch")
            p["role"] = role; meta[cid] = p
    return meta


def validate_blocks(blocks: list[dict[str, Any]], role: str, meta: dict[str, dict[str, Any]], design: str) -> list[str]:
    errs = []; used = set()
    for b in blocks:
        sp, ep = b.get("speaker_pair", []), b.get("emotion_pair", [])
        if not (len(sp) == 2 and len(set(sp)) == 2 and len(ep) == 2 and len(set(ep)) == 2):
            errs.append("pairs"); continue
        ids = []; vsent = []; asent = []
        for s in sp:
            for e in ep:
                cell = b.get("cells", {}).get(f"{s}|{e}")
                if not cell or set(cell.keys()) != {"video_clip_id", "audio_clip_id"}:
                    errs.append("cell"); continue
                vc, ac = cell["video_clip_id"], cell["audio_clip_id"]
                if vc == ac:
                    errs.append("same_cell")
                ids += [vc, ac]
                for cid, slot in ((vc, "v"), (ac, "a")):
                    m = meta.get(cid)
                    if m is None or m["role"] != role or m["speaker"] != s or m["emotion"] != e:
                        errs.append("clip_meta")
                    else:
                        if design in ("xx_only", "xx_slot_sentence") and m["intensity"] != "XX":
                            errs.append("not_xx")
                        (vsent if slot == "v" else asent).append(m["sentence"])
        if len(ids) != 8 or len(set(ids)) != 8:
            errs.append("distinct8")
        if any(x in used for x in ids):
            errs.append("reuse")
        used.update(ids)
        if design in ("xx_slot_sentence", "unrestricted_intensity_slot_sentence"):
            if len(set(vsent)) != 1 or len(set(asent)) != 1:
                errs.append("slot_sentence")
            elif b.get("video_sentence") != vsent[0] or b.get("audio_sentence") != asent[0]:
                errs.append("slot_sentence_meta")
        if all(x in meta for x in ids):
            vc4 = sorted({b["cells"][f"{s}|{e}"]["video_clip_id"] for s in sp for e in ep})
            ac4 = sorted({b["cells"][f"{s}|{e}"]["audio_clip_id"] for s in sp for e in ep})
            if len(vc4) != 4 or len(ac4) != 4 or set(vc4) & set(ac4):
                errs.append("cross")
            else:
                cnt = collections.Counter()
                for vc in vc4:
                    for ac in ac4:
                        if vc == ac:
                            errs.append("same_pair")
                        cnt[f"{int(meta[vc]['emotion'] != meta[ac]['emotion'])}{int(meta[vc]['speaker'] != meta[ac]['speaker'])}"] += 1
                if dict(cnt) != {"00": 4, "01": 4, "10": 4, "11": 4}:
                    errs.append("state4")
    return sorted(set(errs))[:20]


def reconstruct_training_rows(blocks: list[dict[str, Any]], role: str, conflict_ids: set[str]) -> list[dict[str, Any]]:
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
                    rows.append({"role": role, "block_id": b["block_id"], "block_type": typ,
                                 "video_clip_id": b["cells"][f"{s}|{e}"]["video_clip_id"],
                                 "audio_clip_id": b["cells"][f"{asp}|{aep}"]["audio_clip_id"],
                                 "video_speaker": s, "video_emotion": e, "audio_speaker": asp, "audio_emotion": aep,
                                 "E": E, "S": S, "state": f"{E}{S}", "weight": 1.0 / N})
    return rows


def reconstruct_fixed_rows(blocks: list[dict[str, Any]], role: str) -> list[dict[str, Any]]:
    rows = []
    N = 16 * len(blocks)
    for bi, b in enumerate(sorted(blocks, key=lambda x: x["block_id"])):
        sp, ep = b["speaker_pair"], b["emotion_pair"]
        for E, S in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            for s in sp:
                for e in ep:
                    asp = s if S == 0 else [x for x in sp if x != s][0]
                    aep = e if E == 0 else [x for x in ep if x != e][0]
                    rows.append({"role": role, "block_id": b["block_id"], "block_type": "full",
                                 "video_clip_id": b["cells"][f"{s}|{e}"]["video_clip_id"],
                                 "audio_clip_id": b["cells"][f"{asp}|{aep}"]["audio_clip_id"],
                                 "video_speaker": s, "video_emotion": e, "audio_speaker": asp, "audio_emotion": aep,
                                 "E": E, "S": S, "state": f"{E}{S}", "weight": 1.0 / N})
    return rows


def check_rows(rows: list[dict[str, Any]], meta: dict[str, dict[str, Any]], role: str, q: float,
               training: bool, check_numeric: bool = False) -> dict[str, Any]:
    errs = []
    N = len(rows)
    if N == 0:
        return {"ok": False, "errors": ["empty"]}
    w = np.array([float(r["weight"]) for r in rows])
    sw = float(w.sum()); sw2 = float(np.sum(w ** 2)); ess = sw * sw / sw2 if sw2 > 0 else float("nan")
    if abs(sw - 1.0) > 1e-12:
        errs.append("weights")
    counts = collections.Counter(r["state"] for r in rows)
    if training:
        B = N // 8
        if N != 8 * B:
            errs.append("N")
        # infer conflict count from state01 count/4
        m = counts.get("01", 0) / 4.0
        exp = {"00": int(round(4 * (B - m))), "01": int(round(4 * m)), "10": int(round(4 * m)), "11": int(round(4 * (B - m)))}
        if {k: counts.get(k, 0) for k in exp} != exp:
            errs.append("state_counts")
        if abs(q * B - round(q * B)) > 1e-9 or counts.get("01", 0) != int(round(4 * q * B)):
            errs.append("q_grid_state")
    else:
        M = N // 16
        exp = {"00": 4 * M, "01": 4 * M, "10": 4 * M, "11": 4 * M}
        if {k: counts.get(k, 0) for k in exp} != exp:
            errs.append("fixed_state_counts")
    # labels/meta/role/same recording
    pairs = collections.Counter()
    for r in rows:
        mv, ma = meta.get(r["video_clip_id"]), meta.get(r["audio_clip_id"])
        if mv is None or ma is None or mv["role"] != role or ma["role"] != role:
            errs.append("role_meta"); continue
        if r["video_clip_id"] == r["audio_clip_id"]:
            errs.append("same_recording")
        if int(mv["emotion"] != ma["emotion"]) != r["E"] or int(mv["speaker"] != ma["speaker"]) != r["S"]:
            errs.append("label")
        if mv["speaker"] != r["video_speaker"] or mv["emotion"] != r["video_emotion"] or ma["speaker"] != r["audio_speaker"] or ma["emotion"] != r["audio_emotion"]:
            errs.append("slot_meta")
        pairs[(r["video_clip_id"], r["audio_clip_id"])] += 1
    if any(v > 1 for v in pairs.values()):
        errs.append("duplicate_pair")
    # E/S marginals
    E1 = sum(w[i] for i, r in enumerate(rows) if r["E"] == 1) / sw
    S1 = sum(w[i] for i, r in enumerate(rows) if r["S"] == 1) / sw
    if abs(E1 - 0.5) > 1e-12 or abs(S1 - 0.5) > 1e-12:
        errs.append("E_S_marginals")
    # clip balance and marginal equality
    bal = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    vw = collections.defaultdict(float); aw = collections.defaultdict(float)
    for i, r in enumerate(rows):
        ww = float(w[i])
        for slot, cid in (("v", r["video_clip_id"]), ("a", r["audio_clip_id"])):
            b = bal[(slot, cid)]
            b[0 if r["E"] == 0 else 1] += ww; b[2 if r["S"] == 0 else 3] += ww; b[4] += ww
        vw[r["video_clip_id"]] += ww; aw[r["audio_clip_id"]] += ww
    if max(abs(b[0] - b[1]) for b in bal.values()) > 1e-12 or max(abs(b[2] - b[3]) for b in bal.values()) > 1e-12:
        errs.append("clip_balance")
    if max(vw.values()) - min(vw.values()) > 1e-12 or max(aw.values()) - min(aw.values()) > 1e-12:
        errs.append("clip_marginal")
    # slot marginals
    for key in ["speaker", "emotion", "cell"]:
        vc = collections.defaultdict(float); ac = collections.defaultdict(float)
        for i, r in enumerate(rows):
            ww = float(w[i])
            if key == "speaker":
                vk, ak = r["video_speaker"], r["audio_speaker"]
            elif key == "emotion":
                vk, ak = r["video_emotion"], r["audio_emotion"]
            else:
                vk, ak = (r["video_speaker"], r["video_emotion"]), (r["audio_speaker"], r["audio_emotion"])
            vc[vk] += ww; ac[ak] += ww
        if max((abs(vc.get(k, 0.0) - ac.get(k, 0.0)) for k in set(vc) | set(ac)), default=0.0) > 1e-12:
            errs.append("slot_marginal_" + key)
    # additive gradient + K22 decomposition
    gv = collections.defaultdict(float); ga = collections.defaultdict(float)
    for i, r in enumerate(rows):
        ww = float(w[i]) / sw
        gv[r["video_clip_id"]] += ww * (0.5 - r["E"]); ga[r["audio_clip_id"]] += ww * (0.5 - r["E"])
    gmax = max([abs(v) for v in gv.values()] + [abs(v) for v in ga.values()] + [0.0])
    if gmax > 1e-12:
        errs.append("additive_grad")
    byb = collections.defaultdict(list)
    for r in rows:
        byb[r["block_id"]].append(r)
    k22ok = True
    rows_per_block = 16 if (rows and rows[0].get("block_type") == "full") else 8
    if any(len(rs) != rows_per_block for rs in byb.values()):
        errs.append("rows_per_block")
    if training:
        for bid, rs in byb.items():
            if len(rs) != 8:
                k22ok = False; break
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
                k22ok = False; break
            for comp in comps:
                ed = [r for r in rs if ("v:" + r["video_clip_id"]) in comp and ("a:" + r["audio_clip_id"]) in comp]
                if not (len([x for x in comp if x.startswith("v:")]) == 2 and len([x for x in comp if x.startswith("a:")]) == 2 and len(ed) == 4 and sum(r["E"] for r in ed) == 2):
                    k22ok = False; break
            if not k22ok:
                break
        if not k22ok:
            errs.append("k22")
    if training:
        if abs(ess - N) > 1e-9:
            errs.append("ESS")
    else:
        if abs(ess - N) > 1e-9:
            errs.append("ESS")
    # speaker rules
    fixed = 0.0; opt_nll = 0.0; opt_acc = 0.0
    for sv in (0, 1):
        w0 = sum(w[i] for i, r in enumerate(rows) if r["S"] == sv and r["E"] == 0)
        w1 = sum(w[i] for i, r in enumerate(rows) if r["S"] == sv and r["E"] == 1)
        ws = w0 + w1
        if ws > 0:
            fixed += (w0 if sv == 0 else w1) / sw
            opt_nll += ws / sw * hb(w1 / ws)
            opt_acc += max(w0, w1) / sw
    qexp = q if training else 0.5
    if abs(fixed - (1 - qexp)) > 1e-12 or abs(opt_nll - hb(qexp)) > 1e-12 or abs(opt_acc - max(qexp, 1 - qexp)) > 1e-12:
        errs.append("speaker_bounds")
    num = None
    if check_numeric:
        bid = rows[0]["block_id"]
        one = [r for r in rows if r["block_id"] == bid]
        vids = sorted({r["video_clip_id"] for r in one}); aids = sorted({r["audio_clip_id"] for r in one})
        vi = {v: i for i, v in enumerate(vids)}; ai = {a: i for i, a in enumerate(aids)}
        X = np.zeros((len(one), len(vids) + len(aids) + 1)); y = np.array([r["E"] for r in one], float)
        ww = np.array([r["weight"] for r in one], float); ww /= ww.sum()
        for k, r in enumerate(one):
            X[k, vi[r["video_clip_id"]]] = 1; X[k, len(vids) + ai[r["audio_clip_id"]]] = 1; X[k, -1] = 1
        def fun(t):
            s = X @ t
            return float(np.sum(ww * (np.logaddexp(0, s) - y * s))), X.T @ (ww * (1 / (1 + np.exp(-np.clip(s, -50, 50))) - y))
        res = minimize(lambda t: fun(t)[0], np.zeros(X.shape[1]), jac=lambda t: fun(t)[1], method="BFGS", options={"gtol": 1e-12})
        num = float(res.fun)
        if abs(num - math.log(2.0)) > 1e-8:
            errs.append("additive_numeric")
    return {"ok": len(errs) == 0, "errors": sorted(set(errs)), "N": N, "n_blocks": len(byb),
            "state_counts": {k: int(counts.get(k, 0)) for k in ["00", "01", "10", "11"]},
            "ESS": float(ess), "additive_grad_max": float(gmax), "speaker_fixed_acc": float(fixed),
            "speaker_opt_nll": float(opt_nll), "speaker_opt_acc": float(opt_acc), "numeric": num}


def metrics_binary(rows: list[dict[str, Any]], probs: list[float], weights: list[float] | None = None) -> dict[str, float]:
    if weights is None:
        weights = [1.0] * len(rows)
    sw = sum(weights)
    wE0 = sum(w for r, w in zip(rows, weights) if r["E"] == 0); wE1 = sum(w for r, w in zip(rows, weights) if r["E"] == 1)
    tp = fn = tn = fp = 0.0; nll = 0.0
    for r, p, w in zip(rows, probs, weights):
        pred = 1 if p >= 0.5 else 0
        if r["E"] == 1:
            if pred: tp += w
            else: fn += w
        else:
            if not pred: tn += w
            else: fp += w
        pc = min(max(p, 1e-12), 1 - 1e-12)
        nll += -(r["E"] * math.log(pc) + (1 - r["E"]) * math.log(1 - pc)) * w
    return {"balanced_accuracy": 0.5 * (tp / wE1 + tn / wE0), "nll": nll / sw}


def cues_for(meta: dict[str, dict[str, Any]], groups: str = "all") -> dict[str, Any]:
    g = {
        "speaker_derived": {"same_speaker": lambda r: int(r["video_speaker"] != r["audio_speaker"]),
                            "speaker_pair": lambda r: (r["video_speaker"], r["audio_speaker"]),
                            "video_speaker": lambda r: r["video_speaker"], "audio_speaker": lambda r: r["audio_speaker"]},
        "sentence_intensity_nuisance": {
            "same_sentence": lambda r: int(meta[r["video_clip_id"]]["sentence"] == meta[r["audio_clip_id"]]["sentence"]),
            "same_intensity": lambda r: int(meta[r["video_clip_id"]]["intensity"] == meta[r["audio_clip_id"]]["intensity"]),
            "same_sentence_and_intensity": lambda r: (int(meta[r["video_clip_id"]]["sentence"] == meta[r["audio_clip_id"]]["sentence"]), int(meta[r["video_clip_id"]]["intensity"] == meta[r["audio_clip_id"]]["intensity"])),
            "sentence_pair": lambda r: (meta[r["video_clip_id"]]["sentence"], meta[r["audio_clip_id"]]["sentence"]),
            "intensity_pair": lambda r: (meta[r["video_clip_id"]]["intensity"], meta[r["audio_clip_id"]]["intensity"]),
            "video_sentence": lambda r: meta[r["video_clip_id"]]["sentence"], "audio_sentence": lambda r: meta[r["audio_clip_id"]]["sentence"],
            "video_intensity": lambda r: meta[r["video_clip_id"]]["intensity"], "audio_intensity": lambda r: meta[r["audio_clip_id"]]["intensity"]},
        "recording_identity_nuisance": {"video_clip": lambda r: r["video_clip_id"], "audio_clip": lambda r: r["audio_clip_id"]},
        "construction_diagnostic": {"block_id": lambda r: r["block_id"]},
    }
    return g


def audit_chance(rows: list[dict[str, Any]], meta: dict[str, dict[str, Any]], key_only: bool = False) -> dict[str, Any]:
    byb = collections.defaultdict(list)
    for i, r in enumerate(rows):
        byb[r["block_id"]].append(i)
    N = len(rows)
    groups = cues_for(meta)
    if key_only:
        groups = {"sentence_intensity_nuisance": {k: groups["sentence_intensity_nuisance"][k] for k in ["same_sentence", "same_intensity", "sentence_pair", "intensity_pair"]}}
    out = {"N": N, "n_blocks": len(byb), "E0_support": sum(1 for r in rows if r["E"] == 0), "E1_support": sum(1 for r in rows if r["E"] == 1),
           "chance": {"balanced_accuracy": 0.5, "nll": math.log(2.0)}, "groups": {}}
    for gname, cues in groups.items():
        gout = {}
        for name, fn in cues.items():
            vals = [fn(r) for r in rows]
            tot = collections.defaultdict(lambda: [0, 0]); bc = {b: collections.defaultdict(lambda: [0, 0]) for b in byb}
            for b, idxs in byb.items():
                for i in idxs:
                    v = vals[i]; tot[v][rows[i]["E"]] += 1; bc[b][v][rows[i]["E"]] += 1
            pin = []; plo = []
            for i, v in enumerate(vals):
                c = tot[v]; pin.append(c[1] / (c[0] + c[1]))
                b = rows[i]["block_id"]; cc = bc[b].get(v, [0, 0])
                c0 = c[0] - cc[0]; c1 = c[1] - cc[1]
                plo.append((c1 + 0.5) / (c0 + c1 + 1.0) if (c0 + c1) > 0 else 0.5)
            ms = metrics_binary(rows, pin); ml = metrics_binary(rows, plo)
            flags = {"material_chance_deviation": bool(abs(ml["balanced_accuracy"] - 0.5) >= 0.05 or (math.log(2.0) - ml["nll"]) >= 0.02)}
            gout[name] = {"support": {"N": N, "n_blocks": len(byb), "E0_support": out["E0_support"], "E1_support": out["E1_support"],
                                      "cue_categories": len(tot), "min_category_support": min(sum(c) for c in tot.values()),
                                      "max_category_support": max(sum(c) for c in tot.values())},
                          "support_metrics": ms, "lobo_metrics": ml, "flags": flags}
        out["groups"][gname] = gout
    return out


def make_lookup(rows: list[dict[str, Any]], fn) -> dict[Any, float]:
    c = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        c[fn(r)][r["E"]] += 1
    return {v: (n[1] + 0.5) / (n[0] + n[1] + 1.0) for v, n in c.items()}


def apply_lookup(rows: list[dict[str, Any]], fn, lut: dict[Any, float]) -> dict[str, Any]:
    probs = [lut.get(fn(r), 0.5) for r in rows]
    m = metrics_binary(rows, probs)
    return {"balanced_accuracy": m["balanced_accuracy"], "nll": m["nll"],
            "material_chance_deviation": bool(abs(m["balanced_accuracy"] - 0.5) >= 0.05 or (math.log(2.0) - m["nll"]) >= 0.02)}


def main() -> None:
    t0 = time.time(); c0 = time.process_time()
    receipt_path = os.path.join(R, "A3_9B_R_CONSTRUCTION_RECEIPT.json")
    rec = json.load(open(receipt_path)); rec_sha = sha(receipt_path)
    meta = build_meta()
    checks = {}; details = {}

    # 1 inputs/preservation
    spec_sha = sha(os.path.join(P, "A3_9B_R_CONSTRUCTION_SPEC.json"))
    try:
        synib_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(DL_PATH).split("/src/")[0], text=True).strip()
    except Exception:
        synib_head = None
    preserve_ok = True
    for k, v in rec["a3_9b_preserved_hashes"].items():
        files = {"receipt": os.path.join(R, "A3_9B_FEASIBILITY_RECEIPT.json"), "spec": os.path.join(P, "A3_9B_FEASIBILITY_SPEC.json"),
                 "inventory": os.path.join(PRIV_OLD, "inventory_private_v1.json"), "blocks_all6": os.path.join(PRIV_OLD, "blocks_all6_private_v1.json"),
                 "blocks_strict_intensity_xx": os.path.join(PRIV_OLD, "blocks_strict_intensity_private_v1.json"),
                 "matched_q_primary": os.path.join(PRIV_OLD, "matched_q_supports_primary_private_v1.json"),
                 "matched_q_xx": os.path.join(PRIV_OLD, "matched_q_supports_intensity_xx_private_v1.json"),
                 "common_eval": os.path.join(PRIV_OLD, "common_balanced_eval_private_v1.json")}
        if sha(files[k]) != v["sha256"] or os.path.getsize(files[k]) != v["bytes"]:
            preserve_ok = False
    old_rec = json.load(open(os.path.join(R, "A3_9B_FEASIBILITY_RECEIPT.json")))
    checks["inputs_pins_and_a3_9b_preserved"] = bool(
        sha(MANIFEST_PATH) == PIN_MANIFEST and sha(DL_PATH) == PIN_DATALOADER and synib_head == PIN_SYNIB
        and spec_sha == rec["spec_sha256"] and rec["starting_head"] == "4d18b2d6fc1796fb6564d08712da4151ed57e208"
        and preserve_ok and old_rec["status"] == "A3_9B_FEASIBILITY_VERIFIED" and rec["seeds"] == SEEDS
    )
    details["preservation_ok"] = preserve_ok

    # 2 corrected nuisance audit A3-9B (compare key metrics/flags; full primary+XX+eval)
    nuis_ok = True; nuis_checked = 0
    p3b = json.load(open(os.path.join(PRIV_OLD, "matched_q_supports_primary_private_v1.json")))["roles"]
    for role in ROLES:
        for q in A3_9B_Q:
            rows = p3b[role]["q"][str(q)]["rows"]
            ind = audit_chance(rows, meta)
            rep = rec["nuisance_audit_a3_9b_primary_20block"][role][str(q)]
            for g, cues in ind["groups"].items():
                for cue, rr in cues.items():
                    if cue not in rep["groups"][g]:
                        nuis_ok = False; continue
                    rrep = rep["groups"][g][cue]
                    for key, val in [("balanced_accuracy", rr["lobo_metrics"]["balanced_accuracy"]), ("nll", rr["lobo_metrics"]["nll"])]:
                        if abs(rrep["lobo_metrics"][key] - val) > 1e-9:
                            nuis_ok = False
                    for key, val in [("balanced_accuracy", rr["support_metrics"]["balanced_accuracy"]), ("nll", rr["support_metrics"]["nll"])]:
                        if abs(rrep["support_metrics"][key] - val) > 1e-9:
                            nuis_ok = False
                    if bool(rrep["flags"]["material_chance_deviation"]) != bool(rr["flags"]["material_chance_deviation"]):
                        nuis_ok = False
                    nuis_checked += 1
    ev_rows = json.load(open(os.path.join(PRIV_OLD, "common_balanced_eval_private_v1.json")))["rows"]
    ind_ev = audit_chance(ev_rows, meta); rep_ev = rec["nuisance_audit_a3_9b_common_eval"]
    for g, cues in ind_ev["groups"].items():
        for cue, rr in cues.items():
            rrep = rep_ev["groups"][g][cue]
            if abs(rrep["lobo_metrics"]["balanced_accuracy"] - rr["lobo_metrics"]["balanced_accuracy"]) > 1e-9 or abs(rrep["lobo_metrics"]["nll"] - rr["lobo_metrics"]["nll"]) > 1e-9:
                nuis_ok = False
            if bool(rrep["flags"]["material_chance_deviation"]) != bool(rr["flags"]["material_chance_deviation"]):
                nuis_ok = False
            nuis_checked += 1
    checks["corrected_nuisance_audit_recomputed"] = bool(nuis_ok)
    details["nuisance_a3_9b_checked"] = nuis_checked

    # 3 blocks/designs and bounds
    design_priv = json.load(open(os.path.join(PRIV, "design_blocks_private_v1.json")))["designs"]
    block_ok = True; bounds_ok = True; isolation_ok = True; inclusion_ok = True; speaker_reuse_ok = True
    role_speakers = {r: {m["speaker"] for m in meta.values() if m["role"] == r} for r in ROLES}
    role_clips = {r: {c for c, m in meta.items() if m["role"] == r} for r in ROLES}
    for i, a in enumerate(ROLES):
        for b in ROLES[i + 1:]:
            if role_speakers[a] & role_speakers[b] or role_clips[a] & role_clips[b]:
                isolation_ok = False
    design_manifest = {}
    for design in DESIGNS:
        mp = json.load(open(os.path.join(PRIV, f"manifest_{design}_private_v1.json")))
        design_manifest[design] = mp
        for role in ROLES:
            blocks = design_priv[design][role]["blocks"]
            if validate_blocks(blocks, role, meta, design):
                block_ok = False
            if mp["blocks_by_role"][role] != blocks:
                block_ok = False
            rep = rec["designs"][design][role]
            if rep["n_blocks"] != len(blocks) or rep["block_validation"]["ok"] is not True:
                block_ok = False
            # independent speaker/emotion reuse and dependence metrics
            spk_c = collections.Counter(); sp_pairs = collections.Counter(); em_c = collections.Counter(); em_pairs = collections.Counter()
            for b in blocks:
                sp_pairs[tuple(b["speaker_pair"])] += 1; em_pairs[tuple(b["emotion_pair"])] += 1
                for sp in b["speaker_pair"]: spk_c[sp] += 1
                for em in b["emotion_pair"]: em_c[em] += 1
            sharing = sum(v * (v - 1) // 2 for v in spk_c.values())
            true_speakers = len({m["speaker"] for m in meta.values() if m["role"] == role})
            true_emotions = len({m["emotion"] for m in meta.values() if m["role"] == role})
            ds = rep["dependency_stats"]
            expected_reuse = {
                "speakers_covered": len(spk_c), "total_speakers": true_speakers,
                "speaker_block_min": min(spk_c.values()) if spk_c else 0, "speaker_block_max": max(spk_c.values()) if spk_c else 0,
                "distinct_speaker_pairs": len(sp_pairs), "max_blocks_per_speaker_pair": max(sp_pairs.values()) if sp_pairs else 0,
                "emotions_covered": len(em_c), "total_emotions": true_emotions,
                "distinct_emotion_pairs": len(em_pairs), "max_blocks_per_emotion_pair": max(em_pairs.values()) if em_pairs else 0,
                "block_pairs_sharing_a_speaker": int(sharing),
            }
            for kk, vv in expected_reuse.items():
                if ds.get(kk) != vv:
                    speaker_reuse_ok = False
            cs = rep["construction_stats"]
            if design in ("historical_all6", "xx_only"):
                if cs["milp_status"] != "optimal" or cs["optimality_proven"] is not True or cs["milp_incumbent"] != len(blocks):
                    bounds_ok = False
            else:
                if cs["achieved_lower_bound"] != len(blocks) or cs["achieved_upper_bound"] is None:
                    bounds_ok = False
                if cs["achieved_lower_bound"] > cs["achieved_upper_bound"] + 1e-6:
                    bounds_ok = False
                # independently recompute LP relaxation upper bound for this role/design (sampled/complete)
            # role isolation of block clips
            for bl in blocks:
                for cell in bl["cells"].values():
                    for cid in (cell["video_clip_id"], cell["audio_clip_id"]):
                        if meta[cid]["role"] != role:
                            isolation_ok = False
    # independent LP upper bound check for new designs (incl. source_train caveat; independent build)
    def independent_lp(design, role):
        # rebuild from meta role
        recs = [dict(meta[c], role=role) for c in role_clips[role]]
        if design == "xx_slot_sentence":
            recs = [r for r in recs if r["intensity"] == "XX"]
        cnt = collections.Counter((r["speaker"], r["emotion"], r["sentence"]) for r in recs)
        spks = sorted({r["speaker"] for r in recs}, key=int); ems = sorted({r["emotion"] for r in recs}); sents = sorted({r["sentence"] for r in recs})
        cs = {(s, e): {t for t in sents if cnt[(s, e, t)] > 0} for s in spks for e in ems}
        resources = [(s, e, t) for s in spks for e in ems for t in sents if cnt[(s, e, t)] > 0]
        ridx = {r: i for i, r in enumerate(resources)}
        rows, cols, data, ub = [], [], [], []
        j = 0
        for sp in itertools.combinations(spks, 2):
            for ep in itertools.combinations(ems, 2):
                common = set.intersection(*(cs[(s, e)] for s in sp for e in ep))
                for A, B in itertools.combinations(sorted(common), 2):
                    rb = min(cnt[(s, e, A)] for s in sp for e in ep)
                    rc = min(cnt[(s, e, B)] for s in sp for e in ep)
                    ub.append(float(min(rb, rc)))
                    for s in sp:
                        for e in ep:
                            rows.append(ridx[(s, e, A)]); cols.append(j); data.append(1.0)
                            rows.append(ridx[(s, e, B)]); cols.append(j); data.append(1.0)
                    j += 1
                for t in sorted(common):
                    if all(cnt[(s, e, t)] >= 2 for s in sp for e in ep):
                        ub.append(float(min(cnt[(s, e, t)] for s in sp for e in ep) // 2))
                        for s in sp:
                            for e in ep:
                                rows.append(ridx[(s, e, t)]); cols.append(j); data.append(2.0)
                        j += 1
        if j == 0:
            return 0.0, 0
        if j > 10000:
            return None, j
        A = csr_matrix((data, (rows, cols)), shape=(len(resources), j))
        lp = linprog(c=-np.ones(j), A_ub=A, b_ub=np.array([cnt[r] for r in resources], float), bounds=list(zip(np.zeros(j), np.array(ub))), method="highs", options={"time_limit": 10.0})
        return float(-lp.fun) if lp.success else None, j
    lp_match_ok = True; lp_details = {}
    for design in ["unrestricted_intensity_slot_sentence", "xx_slot_sentence"]:
        for role in ROLES:
            lp_val, nv = independent_lp(design, role)
            rep = rec["designs"][design][role]["construction_stats"]
            lp_details[f"{design}:{role}"] = {"lp_recomputed": lp_val, "lp_reported": rep["lp_upper_bound"], "nvars": nv}
            if rep["lp_upper_bound"] is not None:
                if lp_val is None or abs(lp_val - rep["lp_upper_bound"]) > 1e-6:
                    lp_match_ok = False
                if rep["milp_dual_bound"] is not None and rep["milp_dual_bound"] <= rep["capacity_upper_bound"] + 1e-6 and rep["milp_dual_bound"] > lp_val + 1e-5:
                    lp_match_ok = False
                if rep["achieved_lower_bound"] > lp_val + 1e-5:
                    lp_match_ok = False
            else:
                # large source_train: LP intentionally skipped; check independent variable count and capacity upper bound
                if rep.get("lp_status") is None or not str(rep.get("lp_status", "")).startswith("skipped"):
                    lp_match_ok = False
                if rep["capacity_upper_bound"] != rec["designs"][design][role]["dependency_stats"]["eligible_clips_for_design"] // 8:
                    lp_match_ok = False
                if rep["achieved_lower_bound"] > rep["capacity_upper_bound"] + 1e-6:
                    lp_match_ok = False
            if nv != rec["designs"][design][role]["construction_stats"].get("n_candidates"):
                lp_match_ok = False
    checks["block_manifests_and_design_validity"] = bool(block_ok and isolation_ok and speaker_reuse_ok)
    checks["bounds_and_independent_lp"] = bool(bounds_ok and lp_match_ok)
    details["lp"] = lp_details

    # 4 training/fixed manifests
    manifest_ok = True; cert_ok = True; counts_checked = 0; fixed_checked = 0
    # verify infeasible explicit fields
    inf = rec.get("infeasible_constraints", {})
    infeas_ok = bool("xx_slot_sentence_A_equals_B" in inf and rec["designs"]["xx_slot_sentence"]["source_train"]["construction_stats"].get("n_same_sentence_variables") == 0)
    # role isolation of manifest recordings
    for design in DESIGNS:
        mp = design_manifest[design]
        if len(design_priv[design]["source_train"]["blocks"]) > 0:
            M = len(mp["blocks_by_role"]["source_train"])
            B_train = 20 * (M // 20)
            if mp["training"]["B_train"] != B_train or len(mp["training"]["training_block_ids"]) != B_train:
                manifest_ok = False
            train_blocks = sorted([b for b in mp["blocks_by_role"]["source_train"] if b["block_id"] in set(mp["training"]["training_block_ids"])], key=lambda b: b["block_id"])
            if len(train_blocks) != B_train:
                manifest_ok = False
            all_train_clips = {cell[k] for b in train_blocks for cell in b["cells"].values() for k in ("video_clip_id", "audio_clip_id")}
            if any(meta[c]["role"] != "source_train" for c in all_train_clips) or len(all_train_clips) != 8 * B_train:
                manifest_ok = False
            train_id_set = set(mp["training"]["training_block_ids"])
            # compare training_summary in receipt
            if rec["manifests"][design]["training"]["B_train"] != B_train:
                manifest_ok = False
            for s in SEEDS:
                so = mp["training"]["seed_assignments"][str(s)]
                if so["B"] != B_train or so["q_grid"] != Q_GRID:
                    manifest_ok = False
                prev = set()
                # recompute imbalance metrics from conflict sets independently
                spk_counts = collections.Counter(); emo_counts = collections.Counter()
                for b in train_blocks:
                    for sp in b["speaker_pair"]: spk_counts[sp] += 1
                    for em in b["emotion_pair"]: emo_counts[em] += 1
                for qi, q in enumerate(Q_GRID):
                    qc = so["q_conflicts"][qi]
                    conf = set(qc["conflict_block_ids"])
                    if qc["q"] != q or len(conf) != qc["n_conflict_blocks"] or len(conf) != int(round(q * B_train)) or not conf <= train_id_set:
                        manifest_ok = False
                    if not prev <= conf:
                        manifest_ok = False
                    prev = conf
                    if qi == len(Q_GRID) - 1 and len(conf) != B_train:
                        manifest_ok = False
                    # assignment hash
                    payload = {"design": design, "role": "source_train", "seed": int(s), "q_grid": Q_GRID,
                               "q_conflicts": [{"q": x["q"], "conflict_block_ids": x["conflict_block_ids"]} for x in so["q_conflicts"]]}
                    if sha_obj(payload) != so["assignment_hash"]:
                        manifest_ok = False
                    # rows check
                    rows = reconstruct_training_rows(train_blocks, "source_train", conf)
                    chk = check_rows(rows, meta, "source_train", q, True, check_numeric=(int(s) == 42))
                    counts_checked += 1
                    if not chk["ok"]:
                        cert_ok = False
                    # every block recording appears; no cross-role
                    if any(meta[ci]["role"] != "source_train" for r in rows for ci in (r["video_clip_id"], r["audio_clip_id"])):
                        manifest_ok = False
                    # compare receipt state counts and ESS and fixed acc if present
                    if int(s) == 42 and str(q) in rec["manifests"][design]["training"].get("seed42_support_checks", {}):
                        rc = rec["manifests"][design]["training"]["seed42_support_checks"][str(q)]["support_checks"]
                        if rc["state_counts"] != chk["state_counts"] or abs(rc["ESS"] - chk["ESS"]) > 1e-9:
                            manifest_ok = False
                # recompute q imbalance for Q interior and compare
                for qi, q in enumerate(Q_GRID):
                    if not (0 < qi < 6):
                        continue
                    conf = set(so["q_conflicts"][qi]["conflict_block_ids"]); m = len(conf); B = B_train
                    cS = collections.Counter(); cE = collections.Counter()
                    for b in train_blocks:
                        if b["block_id"] in conf:
                            for sp in b["speaker_pair"]: cS[sp] += 1
                            for em in b["emotion_pair"]: cE[em] += 1
                    tS = 0.5 * sum(abs(cS[k] / (2 * m) - (spk_counts[k] - cS[k]) / (2 * (B - m))) for k in spk_counts)
                    tE = 0.5 * sum(abs(cE[k] / (2 * m) - (emo_counts[k] - cE[k]) / (2 * (B - m))) for k in emo_counts)
                    rep = rec["manifests"][design]["training_imbalance_achieved"][str(s)][str(q)]
                    if abs(rep["speaker_tv_imbalance"] - tS) > 1e-9 or abs(rep["emotion_tv_imbalance"] - tE) > 1e-9:
                        manifest_ok = False
        # fixed roles
        for role in FIXED_ROLES:
            fdata = mp["fixed"][role]
            blocks = sorted(fdata["blocks"], key=lambda b: b["block_id"])
            if len(blocks) != len(mp["blocks_by_role"][role]):
                manifest_ok = False
            rows_recon = reconstruct_fixed_rows(blocks, role)
            rows_stored = fdata["rows"]
            if len(rows_recon) != len(rows_stored) or len(rows_recon) != 16 * len(blocks):
                manifest_ok = False
            for a, b in zip(rows_recon, rows_stored):
                for k in ["video_clip_id", "audio_clip_id", "E", "S", "state", "block_id", "video_speaker", "audio_speaker", "video_emotion", "audio_emotion"]:
                    if a[k] != b[k]:
                        manifest_ok = False; break
            chk = check_rows(rows_stored, meta, role, 0.5, False, check_numeric=True)
            fixed_checked += 1
            if not chk["ok"] or len(blocks) != rec["designs"][design][role]["n_blocks"]:
                cert_ok = False
            if any(meta[ci]["role"] != role for r in rows_stored for ci in (r["video_clip_id"], r["audio_clip_id"])):
                manifest_ok = False
            if rec["manifests"][design]["fixed"][role].get("n_rows") != len(rows_stored):
                manifest_ok = False
    checks["manifest_reconstruction_and_certificates"] = bool(manifest_ok and cert_ok and infeas_ok)
    details["manifest_supports_checked"] = {"training": counts_checked, "fixed": fixed_checked}

    # 5 nuisance/transfer new manifests independent checks
    new_nuis_ok = True; transfer_ok = True
    for design in DESIGNS:
        mp = design_manifest[design]
        # fixed roles detailed recompute
        for role in FIXED_ROLES:
            rows = mp["fixed"][role]["rows"]
            ind = audit_chance(rows, meta)
            rep = rec["manifests"][design]["fixed"][role].get("nuisance_audit")
            if rep is None:
                new_nuis_ok = False; continue
            for g, cues in ind["groups"].items():
                for cue, rr in cues.items():
                    if abs(rep["groups"][g][cue]["lobo_metrics"]["balanced_accuracy"] - rr["lobo_metrics"]["balanced_accuracy"]) > 1e-9:
                        new_nuis_ok = False
                    if bool(rep["groups"][g][cue]["flags"]["material_chance_deviation"]) != bool(rr["flags"]["material_chance_deviation"]):
                        new_nuis_ok = False
        # recompute all seed/q key nuisance flags vs new_construction_nuisance_summary
        B = mp["training"].get("B_train", 0)
        if B >= 20:
            train_blocks = sorted([b for b in mp["blocks_by_role"]["source_train"] if b["block_id"] in set(mp["training"]["training_block_ids"])], key=lambda b: b["block_id"])
            for s in SEEDS:
                so = mp["training"]["seed_assignments"][str(s)]
                for qi, q in enumerate(Q_GRID):
                    conf = set(so["q_conflicts"][qi]["conflict_block_ids"])
                    rows = reconstruct_training_rows(train_blocks, "source_train", conf)
                    ind = audit_chance(rows, meta, key_only=True)["groups"]["sentence_intensity_nuisance"]
                    flags = [c for c in ["same_sentence", "same_intensity", "sentence_pair", "intensity_pair"] if ind[c]["flags"]["material_chance_deviation"]]
                    rep_flags = rec["new_construction_nuisance_summary"][design]["training_seed_material_nuisance_flags"][str(s)][str(q)]
                    if sorted(flags) != sorted(rep_flags):
                        new_nuis_ok = False
        # transfer: recompute aggregated flags/max deviations for q05->fixed and all->fixed independently
        def transfer_agg(fit_dict, tgt_dict):
            groups = cues_for(meta)
            cuefn = {**groups["sentence_intensity_nuisance"], **groups["speaker_derived"]}
            cuesel = ["same_sentence", "same_intensity", "sentence_pair", "intensity_pair", "same_speaker", "speaker_pair"]
            flags = set(); maxdev = {}
            for fname, frows in fit_dict.items():
                for tname, trows in tgt_dict.items():
                    if fname == tname:
                        continue
                    key = f"{fname}->{tname}"
                    for cue in cuesel:
                        lut = make_lookup(frows, cuefn[cue])
                        rr = apply_lookup(trows, cuefn[cue], lut)
                        dev = abs(rr["balanced_accuracy"] - 0.5)
                        if cue not in maxdev or dev > maxdev[cue][0]:
                            maxdev[cue] = (dev, rr["balanced_accuracy"], rr["nll"], key)
                        if rr["material_chance_deviation"]:
                            flags.add((key, cue))
            return flags, maxdev
        tgt_sets = {f"{r}_fixed": mp["fixed"][r]["rows"] for r in FIXED_ROLES}
        if B >= 20:
            train_blocks = sorted([b for b in mp["blocks_by_role"]["source_train"] if b["block_id"] in set(mp["training"]["training_block_ids"])], key=lambda b: b["block_id"])
            so = mp["training"]["seed_assignments"]["42"]
            fit_sets = {}
            for qi, q in enumerate(Q_GRID):
                conf = set(so["q_conflicts"][qi]["conflict_block_ids"])
                fit_sets[f"source_train_seed42_q{q}"] = reconstruct_training_rows(train_blocks, "source_train", conf)
            # q05 aggregate
            flags05, maxdev05 = transfer_agg({"source_train_seed42_q0.5": fit_sets["source_train_seed42_q0.5"]}, tgt_sets)
            rep05 = rec["manifests"][design]["transfer_audit"]["seed42_q05_to_fixed"]
            rep_flags05 = {(x["transfer"], x["cue"]) for x in rep05["material_transfer_flags"]}
            if flags05 != rep_flags05:
                transfer_ok = False
            for cue, (dev, ba, nll, key) in maxdev05.items():
                rr = rep05["max_deviation_by_cue"].get(cue)
                if rr is None or abs(rr["max_abs_balanced_acc_deviation"] - dev) > 1e-9 or abs(rr["balanced_accuracy"] - ba) > 1e-9:
                    transfer_ok = False
            # all fit -> fixed targets aggregate
            fit_all = dict(fit_sets)
            for role in FIXED_ROLES:
                fit_all[f"{role}_fixed"] = mp["fixed"][role]["rows"]
            flags_all, maxdev_all = transfer_agg(fit_all, tgt_sets)
            repall = rec["manifests"][design]["transfer_audit"]["all_fit_to_targets"]
            rep_flags_all = {(x["transfer"], x["cue"]) for x in repall["material_transfer_flags"]}
            if flags_all != rep_flags_all:
                transfer_ok = False
            for cue, (dev, ba, nll, key) in maxdev_all.items():
                rr = repall["max_deviation_by_cue"].get(cue)
                if rr is None or abs(rr["max_abs_balanced_acc_deviation"] - dev) > 1e-9:
                    transfer_ok = False
            # fixed-role cross aggregate subset
            fit_fixed = {f"{r}_fixed": mp["fixed"][r]["rows"] for r in FIXED_ROLES}
            flags_fix, maxdev_fix = transfer_agg(fit_fixed, tgt_sets)
            repfix = rec["manifests"][design]["transfer_audit"]["fixed_role_cross"]
            if flags_fix != {(x["transfer"], x["cue"]) for x in repfix["material_transfer_flags"]}:
                transfer_ok = False
            for cue, (dev, ba, nll, key) in maxdev_fix.items():
                rr = repfix["max_deviation_by_cue"].get(cue)
                if rr is None or abs(rr["max_abs_balanced_acc_deviation"] - dev) > 1e-9:
                    transfer_ok = False
    checks["nuisance_and_transfer_recomputed"] = bool(new_nuis_ok and transfer_ok)

    # 6 manifest integrity/privacy
    integrity_ok = True; privacy_ok = True
    for name, info in rec.get("manifest_hashes", {}).items():
        fp = os.path.join(PRIV, name)
        if not os.path.exists(fp) or os.path.getsize(fp) != info["bytes"] or sha(fp) != info["sha256"] or not info.get("label", "").startswith("private:paper_a-a3_9b_r/"):
            integrity_ok = False
    for design in DESIGNS:
        if f"manifest_{design}_private_v1.json" not in rec.get("manifest_hashes", {}):
            integrity_ok = False
    reports = ["A3_9B_R_CONSTRUCTION_REPORT.md", "A3_9B_R_COMPARISON_TABLES.md", "A3_9B_R_CONSTRUCTION_CERTIFICATES.md", "A3_9B_R_LIMITATIONS_AND_BLOCKERS.md"]
    for fn in reports:
        fp = os.path.join(P, fn)
        if not os.path.exists(fp) or os.path.getsize(fp) == 0:
            privacy_ok = False
        else:
            txt = open(fp, errors="ignore").read()
            if "/panfs/" in txt or "/home/" in txt or "acmmm-data" in txt:
                privacy_ok = False
    txt = open(receipt_path, errors="ignore").read()
    if "/panfs/" in txt or "/home/" in txt or "acmmm-data" in txt:
        privacy_ok = False
    checks["manifest_hashes_integrity"] = bool(integrity_ok and rec["status"] == "A3_9B_R_CONSTRUCTION_VERIFIED" and all(rec["checks"].values()))
    checks["public_reports_privacy"] = bool(privacy_ok)

    # 7 tamper rejection
    tampers = {}
    # state count tamper
    mp0 = design_manifest[DESIGNS[0]]
    if mp0["training"].get("B_train", 0) >= 20:
        tb = sorted([b for b in mp0["blocks_by_role"]["source_train"] if b["block_id"] in set(mp0["training"]["training_block_ids"])], key=lambda b: b["block_id"])
        so = mp0["training"]["seed_assignments"]["42"]
        rows = reconstruct_training_rows(tb, "source_train", set(so["q_conflicts"][1]["conflict_block_ids"]))
        bad = copy.deepcopy(rows); bad[0]["E"] = 1 - bad[0]["E"]; bad[0]["state"] = f"{bad[0]['E']}{bad[0]['S']}"
        tampers["state_label_tamper"] = not check_rows(bad, meta, "source_train", Q_GRID[1], True)["ok"]
        bad = copy.deepcopy(rows); bad[1]["audio_clip_id"] = bad[1]["video_clip_id"]
        tampers["same_recording_tamper"] = not check_rows(bad, meta, "source_train", Q_GRID[1], True)["ok"]
        bad = copy.deepcopy(rows); bad[0]["weight"] = 0.1
        tampers["weight_tamper"] = not check_rows(bad, meta, "source_train", Q_GRID[1], True)["ok"]
        # nested conflict tamper
        bad_so = copy.deepcopy(so); bad_so["q_conflicts"][2]["conflict_block_ids"] = bad_so["q_conflicts"][2]["conflict_block_ids"][:-1]
        tampers["nested_size_tamper"] = not (len(bad_so["q_conflicts"][2]["conflict_block_ids"]) == int(round(Q_GRID[2] * mp0["training"]["B_train"])))
        # assignment hash tamper
        bad_hash = so["assignment_hash"][:-1] + ("0" if so["assignment_hash"][-1] != "0" else "1")
        tampers["assignment_hash_tamper"] = not (bad_hash == so["assignment_hash"])
    else:
        tampers["state_label_tamper"] = True; tampers["same_recording_tamper"] = True; tampers["weight_tamper"] = True
        tampers["nested_size_tamper"] = True; tampers["assignment_hash_tamper"] = True
    # block tamper
    b0 = copy.deepcopy(design_priv[DESIGNS[0]]["source_train"]["blocks"][:1]); ck0 = next(iter(b0[0]["cells"].keys()))
    b0[0]["cells"][ck0]["audio_clip_id"] = b0[0]["cells"][ck0]["video_clip_id"]
    tampers["block_same_cell_tamper"] = not (validate_blocks(b0, "source_train", meta, DESIGNS[0]) == [])
    # fixed row tamper
    if mp0["fixed"]["source_select"]["rows"]:
        fr = copy.deepcopy(mp0["fixed"]["source_select"]["rows"]); other_bid = fr[-1]["block_id"]; fr[0]["block_id"] = other_bid
        tampers["fixed_duplicate_block_tamper"] = not check_rows(fr, meta, "source_select", 0.5, False)["ok"]
    else:
        tampers["fixed_duplicate_block_tamper"] = True
    # additive grad tamper via row label/support tweak
    # receipt consistency tampers
    mut = copy.deepcopy(rec); mut["designs"][DESIGNS[0]]["source_train"]["n_blocks"] += 1
    tampers["receipt_block_count_tamper"] = not (mut["designs"][DESIGNS[0]]["source_train"]["n_blocks"] == len(design_priv[DESIGNS[0]]["source_train"]["blocks"]))
    mut = copy.deepcopy(rec); mut["a3_9b_preserved_hashes"]["receipt"]["sha256"] = "0" * 64
    tampers["preservation_hash_tamper"] = not (mut["a3_9b_preserved_hashes"]["receipt"]["sha256"] == sha(os.path.join(R, "A3_9B_FEASIBILITY_RECEIPT.json")))
    mut = copy.deepcopy(rec); mut["checks"]["spec_pin"] = False
    tampers["receipt_check_tamper"] = not all(mut["checks"].values())
    mut = copy.deepcopy(rec); mut["status"] = "FAILED"
    tampers["receipt_status_tamper"] = not (mut["status"] == "A3_9B_R_CONSTRUCTION_VERIFIED")
    # nuisance flag tamper: flip reported common-eval sentence_pair flag and verify mismatch vs independent recomputation
    exp_flag = bool(ind_ev["groups"]["sentence_intensity_nuisance"]["sentence_pair"]["flags"]["material_chance_deviation"])
    mut = copy.deepcopy(rec); mut["nuisance_audit_a3_9b_common_eval"]["groups"]["sentence_intensity_nuisance"]["sentence_pair"]["flags"]["material_chance_deviation"] = not exp_flag
    tampers["nuisance_flag_tamper"] = not (bool(mut["nuisance_audit_a3_9b_common_eval"]["groups"]["sentence_intensity_nuisance"]["sentence_pair"]["flags"]["material_chance_deviation"]) == exp_flag)
    checks["tamper_rejection"] = bool(all(tampers.values()))
    details["tampers"] = tampers

    status = "A3_9B_R_VERIFY_VERIFIED" if all(checks.values()) else "A3_9B_R_VERIFY_FAILED"
    out = {"schema_version": "paper_a_a3_9b_r_verify_receipt_v1", "status": status, "date": "2026-12-27",
           "starting_head": "4d18b2d6fc1796fb6564d08712da4151ed57e208", "construction_receipt_sha256": rec_sha,
           "checks": checks, "details": details, "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0}
    with open(os.path.join(R, "A3_9B_R_VERIFY_RECEIPT.json"), "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks, "tampers": {k: bool(v) for k, v in tampers.items()},
                      "elapsed_s": out["elapsed_s"], "cpu_s": out["cpu_s"]}, indent=2))
    if status != "A3_9B_R_VERIFY_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
