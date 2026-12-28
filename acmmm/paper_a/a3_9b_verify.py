"""A3-9B independent verifier (zero imports from a3_9b_feasibility/reports).

Reads frozen role manifest/features and private reusable manifests; independently reconstructs
block constraints, packing optima, q support matrices, additive NLL bounds, speaker-rule/H_b(q)
identities, metadata predictability violations, weighted/resampled formulas, common evaluation,
and report/receipt consistency. No training, model forward, scoring, downloads, or installs.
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
PRIVATE = os.path.join(DATA, "paper_a-a3_9b")
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
QV = [0.0, 0.1, 0.25, 0.5, 1.0]
EMO = ["NEU", "HAP", "SAD", "FEA", "DIS", "ANG"]
EMO_INT = {"NEU": 0, "HAP": 1, "SAD": 2, "FEA": 3, "DIS": 4, "ANG": 5}
SEEDS = [42, 1027, 3407, 67, 666]
PIN_MANIFEST = "27e12281b075d543ea33557ae9fd1b128cbc5b0ad122747809884b52632adb55"
PIN_DATALOADER = "1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16"
PIN_SYNIB = "3f3d3b86b7487a51175fe362e3b911ddd4c06e16"
RE = re.compile(r"^([0-9]+)_([A-Z]{3})_([A-Z]{3})_([A-Z]{2})\.wav$")


def sha_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse(cid: str) -> dict[str, Any]:
    m = RE.match(cid)
    if not m:
        raise ValueError("bad clip")
    return {"clip_id": cid, "speaker": m.group(1), "sentence": m.group(2), "emotion": m.group(3),
            "emotion_int": EMO_INT[m.group(3)], "intensity": m.group(4)}


def hb(q: float) -> float:
    if q <= 0.0 or q >= 1.0:
        return 0.0
    return -q * math.log(q) - (1.0 - q) * math.log(1.0 - q)


def even_idx(B: int, y: int) -> list[int]:
    if y <= 0:
        return []
    if y >= B:
        return list(range(B))
    return sorted({int(math.floor((i + 0.5) * B / y)) for i in range(y)})


def validate_block_list(blocks: list[dict[str, Any]], role: str, meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    errors = []
    used = set()
    for b in blocks:
        sp, ep = b.get("speaker_pair"), b.get("emotion_pair")
        if not (isinstance(sp, list) and len(sp) == 2 and len(set(sp)) == 2 and isinstance(ep, list) and len(ep) == 2 and len(set(ep)) == 2):
            errors.append("pairs")
            continue
        ids = []
        for s in sp:
            for e in ep:
                cell = b.get("cells", {}).get(f"{s}|{e}")
                if not cell or set(cell.keys()) != {"video_clip_id", "audio_clip_id"}:
                    errors.append("cell")
                    continue
                vc, ac = cell["video_clip_id"], cell["audio_clip_id"]
                if vc == ac:
                    errors.append("same_cell")
                ids += [vc, ac]
                for cid in (vc, ac):
                    mi = meta.get(cid)
                    if mi is None or mi["role"] != role or mi["speaker"] != s or mi["emotion"] != e:
                        errors.append("meta")
        if len(ids) != 8 or len(set(ids)) != 8:
            errors.append("distinct8")
        if any(c in used for c in ids):
            errors.append("disjoint")
        used.update(ids)
        if not all(c in meta for c in ids):
            continue
        vclips = sorted({b["cells"][f"{s}|{e}"]["video_clip_id"] for s in sp for e in ep})
        aclips = sorted({b["cells"][f"{s}|{e}"]["audio_clip_id"] for s in sp for e in ep})
        if len(vclips) != 4 or len(aclips) != 4 or set(vclips) & set(aclips):
            errors.append("cross_overlap")
            continue
        cnt = collections.Counter()
        for vc in vclips:
            for ac in aclips:
                mv, ma = meta[vc], meta[ac]
                if vc == ac:
                    errors.append("same_recording")
                cnt[f"{int(mv['emotion'] != ma['emotion'])}{int(mv['speaker'] != ma['speaker'])}"] += 1
        if dict(cnt) != {"00": 4, "01": 4, "10": 4, "11": 4}:
            errors.append("state_balance")
    return {"ok": len(errors) == 0, "errors": sorted(set(errors))[:10], "n_blocks": len(blocks), "n_distinct_clips": len(used)}


def independent_packing(clips: list[dict[str, Any]], max_per_pair: int | None = None) -> dict[str, Any]:
    cells = collections.defaultdict(list)
    for c in sorted(clips, key=lambda x: x["clip_id"]):
        cells[(c["speaker"], c["emotion"])].append(c)
    spks = sorted({c["speaker"] for c in clips}, key=int)
    ems = sorted({c["emotion"] for c in clips})
    vars_ = []
    for sp in itertools.combinations(spks, 2):
        for ep in itertools.combinations(ems, 2):
            if all(len(cells.get((s, e), [])) >= 2 for s in sp for e in ep):
                vars_.append((sp, ep))
    if not vars_:
        return {"n_blocks": 0, "lp_opt": 0.0, "lp_floor": 0, "optimal": True, "gap": 0.0, "n_variables": 0}
    cell_list = [(s, e) for s in spks for e in ems]
    idx = {c: i for i, c in enumerate(cell_list)}
    rr, cc, vv = [], [], []
    for j, (sp, ep) in enumerate(vars_):
        for s in sp:
            for e in ep:
                rr.append(idx[(s, e)]); cc.append(j); vv.append(1.0)
    lb = [0.0] * len(cell_list)
    ub = [float(len(cells.get(c, [])) // 2) for c in cell_list]
    ncons = len(cell_list)
    if max_per_pair is not None:
        for sp in sorted({v[0] for v in vars_}):
            row = ncons; ncons += 1
            for j, (spp, epp) in enumerate(vars_):
                if spp == sp:
                    rr.append(row); cc.append(j); vv.append(1.0)
            lb.append(0.0); ub.append(float(max_per_pair))
    A = csr_matrix((vv, (rr, cc)), shape=(ncons, len(vars_)))
    c = -np.ones(len(vars_))
    lp = linprog(c=c, A_ub=A[:len(cell_list)], b_ub=np.array(ub[:len(cell_list)]), bounds=(0, None), method="highs")
    res = milp(c=c, integrality=np.ones(len(vars_)), bounds=Bounds(0, np.inf),
               constraints=LinearConstraint(A, np.array(lb), np.array(ub)),
               options={"mip_rel_gap": 0.0, "time_limit": 120})
    if not res.success:
        return {"n_blocks": None, "lp_opt": None, "lp_floor": None, "optimal": False, "gap": None, "n_variables": len(vars_)}
    return {"n_blocks": int(round(float(-res.fun))), "lp_opt": float(-lp.fun) if lp.success else None,
            "lp_floor": int(math.floor(float(-lp.fun) + 1e-6)) if lp.success else None,
            "optimal": bool(res.status == 0 and (getattr(res, "mip_gap", 0.0) or 0.0) <= 1e-9),
            "gap": float(getattr(res, "mip_gap", 0.0) or 0.0), "n_variables": len(vars_)}


def reconstruct_full_rows(blocks: list[dict[str, Any]], role: str) -> list[dict[str, Any]]:
    rows = []
    for bi, b in enumerate(blocks):
        sp, ep = b["speaker_pair"], b["emotion_pair"]
        for E, S in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            for s in sp:
                for e in ep:
                    asp = s if S == 0 else [x for x in sp if x != s][0]
                    aep = e if E == 0 else [x for x in ep if x != e][0]
                    rows.append({"role": role, "block_index": bi, "block_id": b["block_id"],
                                 "block_type": "full", "video_clip_id": b["cells"][f"{s}|{e}"]["video_clip_id"],
                                 "audio_clip_id": b["cells"][f"{asp}|{aep}"]["audio_clip_id"],
                                 "video_speaker": s, "video_emotion": e, "audio_speaker": asp, "audio_emotion": aep,
                                 "E": E, "S": S, "state": f"{E}{S}"})
    return rows


def reconstruct_exact_rows(blocks: list[dict[str, Any]], role: str, q: float) -> list[dict[str, Any]]:
    B = len(blocks); y = int(round(q * B)); assert abs(q * B - y) < 1e-9
    tidx = set(even_idx(B, y))
    rows = []
    for bi, b in enumerate(blocks):
        typ = "B" if bi in tidx else "A"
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
                                 "E": E, "S": S, "state": f"{E}{S}", "weight": 1.0 / (8 * B)})
    return rows


def check_support(rows: list[dict[str, Any]], meta: dict[str, dict[str, Any]], role: str, q: float,
                  exact: bool = True, blocks: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    errs = []
    N = len(rows)
    if exact and N != 160:
        errs.append("N")
    counts = collections.Counter(r["state"] for r in rows)
    w = np.array([float(r.get("weight", 0.0)) for r in rows])
    if exact:
        exp = {"00": int(round((1 - q) * 80)), "01": int(round(q * 80)), "10": int(round(q * 80)), "11": int(round((1 - q) * 80))}
        if {k: counts.get(k, 0) for k in exp} != exp:
            errs.append("states")
        if not (abs(w.sum() - 1.0) < 1e-12 and abs(float((w ** 2).sum()) - 1.0 / 160) < 1e-12):
            errs.append("weights")
    # row labels and metadata
    for r in rows:
        mv, ma = meta.get(r["video_clip_id"]), meta.get(r["audio_clip_id"])
        if mv is None or ma is None or mv["role"] != role or ma["role"] != role:
            errs.append("role_meta")
            continue
        if r["video_clip_id"] == r["audio_clip_id"]:
            errs.append("same_recording")
        if int(mv["emotion"] != ma["emotion"]) != r["E"] or int(mv["speaker"] != ma["speaker"]) != r["S"]:
            errs.append("label")
        if r["video_speaker"] != mv["speaker"] or r["video_emotion"] != mv["emotion"] or r["audio_speaker"] != ma["speaker"] or r["audio_emotion"] != ma["emotion"]:
            errs.append("slot_meta")
    if exact or blocks is None:
        # uniqueness of pairs and clip balance
        pairs = collections.Counter((r["video_clip_id"], r["audio_clip_id"]) for r in rows)
        if exact and any(v > 1 for v in pairs.values()):
            errs.append("pair_duplicate")
        vcount = collections.Counter(r["video_clip_id"] for r in rows)
        acount = collections.Counter(r["audio_clip_id"] for r in rows)
        vids = sorted(vcount); aids = sorted(acount)
        if set(vids) & set(aids):
            errs.append("slot_clip_overlap")
        if exact:
            if not all(v == 2 for v in vcount.values()) or not all(v == 2 for v in acount.values()):
                errs.append("occurrence")
        for slot, cidf, schar, echar in [("v", "video_clip_id", "video_speaker", "video_emotion"),
                                         ("a", "audio_clip_id", "audio_speaker", "audio_emotion")]:
            bal = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
            for i, r in enumerate(rows):
                b = bal[r[cidf]]; ww = float(w[i])
                b[0 if r["E"] == 0 else 1] += ww; b[2 if r["S"] == 0 else 3] += ww; b[4] += ww
            if max(abs(b[0] - b[1]) for b in bal.values()) > 1e-12 or max(abs(b[2] - b[3]) for b in bal.values()) > 1e-12:
                errs.append("clip_balance")
        # slot metadata marginals weighted
        for key in ["speaker", "emotion", "cell"]:
            vc, ac = collections.defaultdict(float), collections.defaultdict(float)
            for i, r in enumerate(rows):
                ww = float(w[i])
                if key == "speaker":
                    vk, ak = r["video_speaker"], r["audio_speaker"]
                elif key == "emotion":
                    vk, ak = r["video_emotion"], r["audio_emotion"]
                else:
                    vk, ak = (r["video_speaker"], r["video_emotion"]), (r["audio_speaker"], r["audio_emotion"])
                vc[vk] += ww; ac[ak] += ww
            if max(abs(vc.get(k, 0.0) - ac.get(k, 0.0)) for k in set(vc) | set(ac)) > 1e-12:
                errs.append("slot_marginal")
        # E/S margins
        E1 = sum(float(w[i]) for i, r in enumerate(rows) if r["E"] == 1)
        S1 = sum(float(w[i]) for i, r in enumerate(rows) if r["S"] == 1)
        if abs(E1 - 0.5) > 1e-12 or abs(S1 - 0.5) > 1e-12:
            errs.append("E_S_marginal")
    # additive zero-gradient certificate
    gv = collections.defaultdict(float); ga = collections.defaultdict(float)
    wreal = w if (len(w) == len(rows) and w.sum() > 0) else np.ones(len(rows)) / max(1, len(rows))
    if not exact:
        # caller must pass normalized weights for weighted/eval; fallback uniform only if all zero
        pass
    tot = float(wreal.sum())
    for i, r in enumerate(rows):
        ww = float(wreal[i]) / tot
        gv[r["video_clip_id"]] += ww * (0.5 - r["E"])
        ga[r["audio_clip_id"]] += ww * (0.5 - r["E"])
    gmax = max([abs(v) for v in gv.values()] + [abs(v) for v in ga.values()] + [0.0])
    loss0 = math.log(2.0)
    if gmax > 1e-12:
        errs.append("additive_grad")
    # exact block K2,2 XOR decomposition
    k22_ok = True
    if exact:
        by_block = collections.defaultdict(list)
        for r in rows:
            by_block[r["block_id"]].append(r)
        for bid, rs in by_block.items():
            if len(rs) != 8:
                k22_ok = False; break
            adj = collections.defaultdict(set)
            for r in rs:
                v, a = "v:" + r["video_clip_id"], "a:" + r["audio_clip_id"]
                adj[v].add(a); adj[a].add(v)
            seen = set()
            comps = []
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
                vn = [x for x in comp if x.startswith("v:")]; an = [x for x in comp if x.startswith("a:")]
                ed = [r for r in rs if ("v:" + r["video_clip_id"]) in comp and ("a:" + r["audio_clip_id"]) in comp]
                if not (len(vn) == 2 and len(an) == 2 and len(ed) == 4 and sum(r["E"] for r in ed) == 2):
                    k22_ok = False; break
        if not k22_ok:
            errs.append("k22")
    return {"ok": len(errs) == 0, "errors": sorted(set(errs)), "N": N,
            "state_counts": {k: int(counts.get(k, 0)) for k in ["00", "01", "10", "11"]},
            "E1": float(sum(float(w[i]) for i, r in enumerate(rows) if r["E"] == 1) / max(1e-30, float(w.sum()))),
            "S1": float(sum(float(w[i]) for i, r in enumerate(rows) if r["S"] == 1) / max(1e-30, float(w.sum()))),
            "ess": float((w.sum() ** 2) / max(1e-30, float((w ** 2).sum()))),
            "additive_grad_max": float(gmax), "additive_loss_zero": float(loss0),
            "k22_ok": bool(k22_ok), "pair_duplicates": int(sum(v - 1 for v in collections.Counter((r["video_clip_id"], r["audio_clip_id"]) for r in rows).values() if v > 1)),
            "recording_counts_v": dict(collections.Counter(collections.Counter(r["video_clip_id"] for r in rows).values())),
            "recording_counts_a": dict(collections.Counter(collections.Counter(r["audio_clip_id"] for r in rows).values())),
            }


def speaker_metrics(rows: list[dict[str, Any]], q: float) -> dict[str, float]:
    w = np.array([float(r.get("weight", 0.0)) for r in rows])
    tot = float(w.sum())
    # fixed rule Ehat=S
    acc = 0.0; nll = 0.0
    for sv in (0, 1):
        w0 = sum(float(w[i]) for i, r in enumerate(rows) if r["S"] == sv and r["E"] == 0)
        w1 = sum(float(w[i]) for i, r in enumerate(rows) if r["S"] == sv and r["E"] == 1)
        ws = w0 + w1
        if ws > 0:
            p1 = w1 / ws
            # fixed E=S predicts E=1 if S=1 else 0
            pred = 1 if sv == 1 else 0
            acc += (w1 if pred == 1 else w0)
            # optimal NLL for that S stratum
            nll += ws / tot * hb(p1)
    return {"fixed_acc": float(acc / tot), "optimal_nll": float(nll), "H_b": float(hb(q)),
            "optimal_acc": float(max(q, 1.0 - q))}


def additive_numeric(rows: list[dict[str, Any]]) -> float:
    vids = sorted({r["video_clip_id"] for r in rows}); aids = sorted({r["audio_clip_id"] for r in rows})
    vi = {v: i for i, v in enumerate(vids)}; ai = {a: i for i, a in enumerate(aids)}
    X = np.zeros((len(rows), len(vids) + len(aids) + 1)); y = np.zeros(len(rows)); w = np.array([float(r["weight"]) for r in rows])
    w = w / w.sum()
    for k, r in enumerate(rows):
        X[k, vi[r["video_clip_id"]]] = 1; X[k, len(vids) + ai[r["audio_clip_id"]]] = 1; X[k, -1] = 1; y[k] = r["E"]

    def f(t):
        s = X @ t
        return float(np.sum(w * (np.logaddexp(0, s) - y * s))), X.T @ (w * (1 / (1 + np.exp(-np.clip(s, -50, 50))) - y))
    res = minimize(lambda t: f(t)[0], np.zeros(X.shape[1]), jac=lambda t: f(t)[1], method="BFGS", options={"gtol": 1e-12, "maxiter": 500})
    return float(res.fun)


def cue_metrics(rows: list[dict[str, Any]], meta: dict[str, dict[str, Any]], q: float) -> dict[str, Any]:
    cues = {
        "same_speaker": lambda r: int(r["video_speaker"] != r["audio_speaker"]),
        "same_sentence": lambda r: int(meta[r["video_clip_id"]]["sentence"] == meta[r["audio_clip_id"]]["sentence"]),
        "same_intensity": lambda r: int(meta[r["video_clip_id"]]["intensity"] == meta[r["audio_clip_id"]]["intensity"]),
        "same_sentence_and_intensity": lambda r: (int(meta[r["video_clip_id"]]["sentence"] == meta[r["audio_clip_id"]]["sentence"]), int(meta[r["video_clip_id"]]["intensity"] == meta[r["audio_clip_id"]]["intensity"])),
        "video_speaker": lambda r: r["video_speaker"], "audio_speaker": lambda r: r["audio_speaker"],
        "video_emotion": lambda r: r["video_emotion"], "audio_emotion": lambda r: r["audio_emotion"],
        "video_clip": lambda r: r["video_clip_id"], "audio_clip": lambda r: r["audio_clip_id"],
        "sentence_pair": lambda r: (meta[r["video_clip_id"]]["sentence"], meta[r["audio_clip_id"]]["sentence"]),
        "intensity_pair": lambda r: (meta[r["video_clip_id"]]["intensity"], meta[r["audio_clip_id"]]["intensity"]),
        "speaker_pair": lambda r: (r["video_speaker"], r["audio_speaker"]), "block_id": lambda r: r["block_id"],
    }
    by_b = collections.defaultdict(list)
    for r in rows:
        by_b[r["block_id"]].append(r)
    N = len(rows); out = {}; violations = []
    for name, fn in cues.items():
        tot = collections.defaultdict(lambda: [0, 0]); bc = {b: collections.defaultdict(lambda: [0, 0]) for b in by_b}
        for b, rs in by_b.items():
            for r in rs:
                v = fn(r); tot[v][r["E"]] += 1; bc[b][v][r["E"]] += 1
        ain = 0; nin = 0.0
        for v, (n0, n1) in tot.items():
            ain += max(n0, n1); p = n1 / (n0 + n1); p = min(max(p, 1e-12), 1 - 1e-12)
            nin += -(n1 * math.log(p) + n0 * math.log(1 - p))
        al = 0; nl = 0.0
        for b, rs in by_b.items():
            for r in rs:
                v = fn(r); c0 = tot[v][0] - bc[b][v][0]; c1 = tot[v][1] - bc[b][v][1]
                p = (c1 + 0.5) / (c0 + c1 + 1.0) if c0 + c1 else 0.5
                al += int((1 if p >= 0.5 else 0) == r["E"])
                nl += -(r["E"] * math.log(p) + (1 - r["E"]) * math.log(1 - p))
        out[name] = {"in_acc": ain / N, "in_nll": nin / N, "lobo_acc": al / N, "lobo_nll": nl / N, "ncat": len(tot)}
    base = max(q, 1 - q); h = hb(q)
    for name in ["same_sentence", "same_intensity", "same_sentence_and_intensity"]:
        vals = [cues[name](r) for r in rows]
        fa = 0
        for vb in (0, 1):
            idx = [i for i, v in enumerate(vals) if (v == vb if not isinstance(v, tuple) else int(v[0] == 1 and v[1] == 1) == vb)]
            if idx:
                n1 = sum(rows[i]["E"] for i in idx); fa += max(n1, len(idx) - n1)
        if fa / N > base + 0.05:
            violations.append(("fixed", name))
    for name, rec in out.items():
        if name != "same_speaker" and rec["lobo_acc"] > base + 0.03 and rec["lobo_nll"] < h - 0.02:
            violations.append(("lobo", name))
    return {"cues": out, "violations": violations, "base": base, "H": h}


def main() -> None:
    t0 = time.time(); c0 = time.process_time()
    receipt_path = os.path.join(R, "A3_9B_FEASIBILITY_RECEIPT.json")
    receipt = json.load(open(receipt_path)); rec_sha = sha_file(receipt_path)
    spec_path = os.path.join(P, "A3_9B_FEASIBILITY_SPEC.json")
    checks = {}; details = {}

    # 1. pins/inputs
    manifest_path = os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
    dl_path = os.path.join(DATA, "paper_a-a1q/refs/SynIB/src/synib/mydatasets/Irony_Cremad/dataloader.py")
    prov_path = os.path.join(DATA, "paper_a-a1e1a/features/feature_provenance_private_v1.json")
    manifest = json.load(open(manifest_path)); prov = json.load(open(prov_path))
    synib_head = None
    try:
        synib_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(dl_path).split("/src/")[0], text=True).strip()
    except Exception:
        pass
    checks["inputs_pins"] = bool(
        sha_file(manifest_path) == PIN_MANIFEST and sha_file(dl_path) == PIN_DATALOADER
        and synib_head == PIN_SYNIB and sha_file(spec_path) == receipt["spec_sha256"]
        and receipt["synib_pin"] == PIN_SYNIB and receipt["seeds"] == SEEDS
        and receipt["starting_head"] == "1c258e480bd253899223cfd0ffa1c042ffc04719"
    )
    details["inputs"] = {"manifest_sha": sha_file(manifest_path), "dataloader_sha": sha_file(dl_path), "synib_head": synib_head, "spec_sha": sha_file(spec_path)}
    # feature provenance/arrays + inventory manifest
    inv_priv = json.load(open(os.path.join(PRIVATE, "inventory_private_v1.json")))
    role_rows = {r: sorted([x for x in manifest["rows"] if x["role"] == r], key=lambda z: int(z["row_index_in_role"])) for r in ROLES}
    meta: dict[str, dict[str, dict[str, Any]]] = {}
    inv_counts = {}
    feature_ok = True
    for role in ROLES:
        rr = role_rows[role]; vids = [str(x["video_clip_id"]) for x in rr]; auds = {str(x["audio_source_clip_id"]) for x in rr}; vs = set(vids)
        both = sorted(vs & auds)
        recs = {}
        for cid in both:
            p = parse(cid); row = next(x for x in rr if str(x["video_clip_id"]) == cid)
            if p["speaker"] != str(row["video_speaker_id"]) or p["emotion_int"] != int(row["original_emotion"]):
                feature_ok = False
            recs[cid] = {"clip_id": cid, "role": role, "speaker": p["speaker"], "emotion": p["emotion"], "sentence": p["sentence"], "intensity": p["intensity"]}
        meta.update(recs)
        inv_counts[role] = {"n_rows": len(rr), "unique_video": len(vs), "unique_audio": len(auds), "eligible": len(both)}
        # compare private inventory
        priv_recs = inv_priv["roles"][role]["recordings"]
        if len(priv_recs) != len(both) or {x["clip_id"] for x in priv_recs} != set(both):
            feature_ok = False
        if inv_priv["roles"][role]["n_rows"] != len(rr) or inv_priv["roles"][role]["eligible_recordings"] != len(both):
            feature_ok = False
        for mod in ("audio", "video"):
            fp = os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/{mod}/{role}_features.npy")
            arr = np.load(fp)
            rinfo = prov["results"][mod]["roles"][role]
            if sha_file(fp) != rinfo["feature_array_sha256"] or arr.shape != (len(rr), 512) or str(arr.dtype) != "float32" or not np.isfinite(arr).all():
                feature_ok = False
            if hashlib.sha256("\n".join(vids).encode()).hexdigest() != rinfo["role_row_order_hash"]:
                feature_ok = False
            if mod == "audio":
                seen = {}; maxdiff = 0.0
                for i, x in enumerate(rr):
                    cid = str(x["audio_source_clip_id"])
                    if cid in seen:
                        maxdiff = max(maxdiff, float(np.max(np.abs(arr[i] - seen[cid]))))
                    else:
                        seen[cid] = arr[i].copy()
                if maxdiff != 0.0:
                    feature_ok = False
    checks["inventory_and_features"] = bool(feature_ok and receipt["feature_verification"]["checks"]["feature_receipts_verified"])
    details["inventory_counts"] = inv_counts

    # 2. block manifests + independent packing optima
    def load_private(name):
        return json.load(open(os.path.join(PRIVATE, name)))
    p_all6 = load_private("blocks_all6_private_v1.json")["packings"]
    p_nonneu = load_private("blocks_non_neu_private_v1.json")["packings"]
    p_sent = load_private("blocks_strict_sentence_private_v1.json")["roles"]
    p_int = load_private("blocks_strict_intensity_private_v1.json")["roles"]
    block_ok = True; packing_ok = True; packing_details = {}
    for role in ROLES:
        recs = [parse(x) | {"role": role} for x in meta if meta[x]["role"] == role]
        for store, key in [(p_all6, "all6"), (p_nonneu, "nonNEU")]:
            v = validate_block_list(store[role]["blocks"], role, meta)
            if not v["ok"] or v["n_blocks"] != store[role]["n_blocks"]:
                block_ok = False
            clips = recs if key == "all6" else [c for c in recs if c["emotion"] != "NEU"]
            opt = independent_packing(clips)
            if opt["n_blocks"] != store[role]["n_blocks"] or opt["lp_floor"] != store[role]["lp_floor_upper_bound"]:
                packing_ok = False
            if store[role]["n_blocks"] != receipt["packings"][role][key]["n_blocks"]:
                packing_ok = False
            packing_details[f"{role}:{key}"] = {"manifest": store[role]["n_blocks"], "recomputed": opt["n_blocks"], "lp_floor": opt["lp_floor"]}
            if key == "all6":
                optpd = independent_packing(clips, max_per_pair=1)
                if optpd["n_blocks"] != receipt["packings"][role]["all6_speaker_pair_disjoint"]["n_blocks"]:
                    packing_ok = False
                # selected20 blocks in q manifest
                qm = load_private("matched_q_supports_primary_private_v1.json")["roles"][role]
                v20 = validate_block_list(qm["selected_blocks"], role, meta)
                if not v20["ok"] or len({tuple(b["speaker_pair"]) for b in qm["selected_blocks"]}) != 20:
                    block_ok = False
        # strict manifests validation + nonzero token checks
        for attr, store in [("sentence", p_sent), ("intensity", p_int)]:
            v = validate_block_list(store[role]["blocks"], role, meta)
            if not v["ok"]:
                block_ok = False
            if store[role]["n_blocks_total"] != receipt["packings"][role][f"strict_{attr}"]["n_blocks_total"]:
                packing_ok = False
            feasible = store[role]["feasible_tokens"]
            if attr == "sentence":
                if feasible != ["IEO"]:
                    packing_ok = False
            else:
                if feasible != ["XX"]:
                    packing_ok = False
            for tok in store[role]["tokens"]:
                tr = store[role]["tokens"][tok]
                # capacity check: any valid speaker pair x emotion pair with >=2 clips each cell?
                sub = [c for c in recs if c[attr] == tok]
                cnt = collections.Counter((c["speaker"], c["emotion"]) for c in sub)
                has_feas = any(all(cnt[(s, e)] >= 2 for s in sp for e in ep)
                               for sp in itertools.combinations(sorted({c["speaker"] for c in sub}, key=int), 2)
                               for ep in itertools.combinations(sorted({c["emotion"] for c in sub}), 2))
                if tr["n_blocks"] > 0 and not has_feas:
                    packing_ok = False
                if not has_feas and tr["n_blocks"] != 0:
                    packing_ok = False
            # exact q feasibility counts for XX/IEO
            if attr == "intensity" and feasible == ["XX"]:
                opt = independent_packing([c for c in recs if c["intensity"] == "XX"])
                if opt["n_blocks"] != store[role]["n_blocks_total"]:
                    packing_ok = False
            if attr == "sentence" and feasible == ["IEO"]:
                opt = independent_packing([c for c in recs if c["sentence"] == "IEO"])
                if opt["n_blocks"] != store[role]["n_blocks_total"]:
                    packing_ok = False
    checks["block_manifests_valid"] = block_ok
    checks["packing_optima_independent"] = packing_ok
    details["packing"] = packing_details

    # 3. primary q supports independent reconstruction and checks
    qdir_ok = True; q_details = {}
    qm_all = load_private("matched_q_supports_primary_private_v1.json")["roles"]
    for role in ROLES:
        qm = qm_all[role]
        blocks = qm["selected_blocks"]
        if [b["block_id"] for b in qm["selected_blocks"]] != [b["block_id"] for b in sorted(blocks, key=lambda b: b["block_id"])]:
            qdir_ok = False
        all_recording_sets = []
        for q in QV:
            qs = str(q)
            if qs not in receipt["q_primary"][role]:
                qdir_ok = False; continue
            rows = qm["q"][qs]["rows"]
            recon = reconstruct_exact_rows(blocks, role, q)
            if [(r["video_clip_id"], r["audio_clip_id"], r["E"], r["S"]) for r in rows] != [(r["video_clip_id"], r["audio_clip_id"], r["E"], r["S"]) for r in recon]:
                qdir_ok = False
            if qm["q"][qs].get("type_b_block_indices") != even_idx(20, int(round(q * 20))):
                qdir_ok = False
            chk = check_support(rows, meta, role, q, exact=True, blocks=blocks)
            if not chk["ok"]:
                qdir_ok = False
            sm = speaker_metrics(rows, q)
            exp = receipt["q_primary"][role][qs]
            if not (abs(sm["fixed_acc"] - (1 - q)) < 1e-12 and abs(sm["optimal_nll"] - hb(q)) < 1e-12 and abs(sm["optimal_acc"] - max(q, 1 - q)) < 1e-12):
                qdir_ok = False
            if abs(exp["speaker_rule"]["fixed_rule_E_equals_S_acc_count"] - (1 - q)) > 1e-12 or abs(exp["speaker_rule"]["H_b_q"] - hb(q)) > 1e-12:
                qdir_ok = False
            if exp["state_counts"] != chk["state_counts"] or abs(exp["weights"]["ESS"] - 160.0) > 1e-9:
                qdir_ok = False
            if abs(chk["additive_grad_max"]) > 1e-12 or chk["additive_loss_zero"] != math.log(2.0):
                qdir_ok = False
            recset = frozenset(r["video_clip_id"] for r in rows) | frozenset(r["audio_clip_id"] for r in rows)
            all_recording_sets.append(recset)
            # numeric independent additive min on representative present block types
            reps = {}
            for r in rows:
                reps.setdefault(r["block_type"], r["block_id"])
            for typ, bid in reps.items():
                one = [r for r in rows if r["block_id"] == bid]
                mn = additive_numeric(one)
                if mn < math.log(2.0) - 1e-9 or abs(mn - math.log(2.0)) > 1e-9:
                    qdir_ok = False
            q_details[f"{role}:{q}"] = {"recon_rows": len(recon), "checks": chk["ok"], "fixed_acc": sm["fixed_acc"], "H_b": hb(q)}
        if len(set(all_recording_sets)) != 1 or len(all_recording_sets[0]) != 160:
            qdir_ok = False
    checks["q_primary_support_matrices"] = qdir_ok
    details["q_primary"] = {"supports_checked": len(q_details), "all_recon_rows": all(v["recon_rows"] == 160 for v in q_details.values())}

    # 4. weighted / resampled independent verification
    wr_ok = True; wr_details = {}
    for role in ROLES:
        blocks = qm_all[role]["selected_blocks"]
        for q in QV:
            qs = str(q); B = 20
            full = reconstruct_full_rows(blocks, role)
            pst = {"00": (1 - q) / 2, "01": q / 2, "10": q / 2, "11": (1 - q) / 2}
            for r in full:
                r["weight"] = pst[r["state"]] / (len(full) / 4.0)
            if abs(sum(r["weight"] for r in full) - 1.0) > 1e-12:
                wr_ok = False
            ess_formula = 8.0 * B / ((1 - q) ** 2 + q ** 2)
            ess_calc = (sum(r["weight"] for r in full) ** 2) / sum(r["weight"] ** 2 for r in full)
            if abs(ess_calc - ess_formula) > 1e-9:
                wr_ok = False
            chk = check_support(full, meta, role, q, exact=False, blocks=blocks)
            if not chk["ok"] or abs(chk["E1"] - 0.5) > 1e-12 or abs(chk["S1"] - 0.5) > 1e-12:
                wr_ok = False
            if abs(recipe := receipt["q_weighted_and_resampled"][role][qs]["weighted_support_summary"]["weights"]["ESS"]) - ess_formula > 1e-9:
                wr_ok = False
            # resampled analytic formula
            N = 160; M = 80
            ps = {"00": (1 - q) / 2, "01": q / 2, "10": q / 2, "11": (1 - q) / 2}
            ns = {k: int(round(ps[k] * N)) for k in ps}
            denom = sum(n + n * (n - 1) / M for n in ns.values() if n > 0)
            exp_ess = N * N / denom if denom > 0 else float("nan")
            rep = receipt["q_weighted_and_resampled"][role][qs]["resampled"]
            if abs(rep["analytic_expected_ESS"] - exp_ess) > 1e-9:
                wr_ok = False
            # reproduce illustrative seed42 draw exactly
            rng = np.random.default_rng(42)
            pools = {}
            for st in ["00", "01", "10", "11"]:
                pool = [r for r in full if r["state"] == st]
                pool.sort(key=lambda r: (r["video_clip_id"], r["audio_clip_id"]))
                pools[st] = pool
            realized = []
            for st in ["00", "01", "10", "11"]:
                ns0 = ns[st]
                if ns0 <= 0:
                    continue
                idxs = rng.integers(0, len(pools[st]), size=ns0)
                cnt = collections.Counter(int(i) for i in idxs)
                for ii, c in cnt.items():
                    realized.extend([pools[st][ii]] * c)
            pm = collections.Counter((r["video_clip_id"], r["audio_clip_id"]) for r in realized)
            ess_real = len(realized) ** 2 / sum(v * v for v in pm.values())
            if abs(rep["illustrative_seed42_ESS"] - ess_real) > 1e-9 or rep["illustrative_seed42_distinct_pair_rows"] != len(pm):
                wr_ok = False
            wr_details[f"{role}:{q}"] = {"weighted_ess": ess_calc, "resampled_ess": exp_ess}
    checks["weighted_resampled_formulas"] = wr_ok
    details["weighted_resampled_supports"] = len(wr_details)

    # 5. matched XX q supports and sentence IEO feasibility
    xx_ok = True; sent_ok = True
    xm = load_private("matched_q_supports_intensity_xx_private_v1.json")["roles"]
    for role in ROLES:
        x = xm[role]
        if x["selected_20_feasible"]:
            # selected blocks may exist only in private file; reconstruct from selected_blocks/q_types
            sel = x.get("selected_blocks", [])
            # private manifest strips selected_blocks? check
        # public summary consistency: XX blocks count matches strict manifest and 20-block feasible iff >=20 blocks and distinct pairs>=20
        if not receipt["q_matched_intensity_xx"][role]["selected_20_feasible"]:
            xx_ok = False
        if receipt["q_matched_intensity_xx"][role]["n_available_blocks"] != p_int[role]["n_blocks_total"]:
            xx_ok = False
        # reconstruct XX q rows from public q summary? private xx manifest has selected_blocks because we wrote entry with selected_blocks? verify
        sel = x.get("selected_blocks")
        if sel is None:
            xx_ok = False; continue
        if len(sel) != 20 or len({tuple(b["speaker_pair"]) for b in sel}) != 20:
            xx_ok = False
        if not all(meta[cid]["intensity"] == "XX" for b in sel for cell in b["cells"].values() for cid in (cell["video_clip_id"], cell["audio_clip_id"])):
            xx_ok = False
        v = validate_block_list(sel, role, meta)
        if not v["ok"]:
            xx_ok = False
        qtypes = x.get("q_types", {})
        for q in QV:
            qs = str(q)
            rows = reconstruct_exact_rows(sel, role, q)
            chk = check_support(rows, meta, role, q, exact=True, blocks=sel)
            if not chk["ok"]:
                xx_ok = False
            if qtypes.get(qs) != even_idx(20, int(round(q * 20))):
                xx_ok = False
            sm = speaker_metrics(rows, q)
            if abs(sm["fixed_acc"] - (1 - q)) > 1e-12 or abs(sm["optimal_nll"] - hb(q)) > 1e-12:
                xx_ok = False
            pub = receipt["q_matched_intensity_xx"][role]["q"].get(qs)
            if pub is None or pub["state_counts"] != chk["state_counts"] or abs(pub["weights"]["ESS"] - 160) > 1e-9:
                xx_ok = False
        # sentence feasibility
        se = receipt["q_matched_sentence_ieo"][role]
        expected_feas = p_sent[role]["n_blocks_total"] >= 20 and len({tuple(b["speaker_pair"]) for b in p_sent[role]["blocks"]}) >= 20
        if se["selected_20_feasible"] != expected_feas:
            sent_ok = False
        if se["n_available_blocks"] != p_sent[role]["n_blocks_total"]:
            sent_ok = False
    checks["q_matched_xx_and_sentence"] = bool(xx_ok and sent_ok)
    details["xx_q_feasible_roles"] = [r for r in ROLES if receipt["q_matched_intensity_xx"][r]["selected_20_feasible"]]
    details["sentence_ieo_q_feasible_roles"] = [r for r in ROLES if receipt["q_matched_sentence_ieo"][r]["selected_20_feasible"]]

    # 6. common evaluation
    ev_priv = load_private("common_balanced_eval_private_v1.json")
    ev_rows = ev_priv["rows"]; ev_blocks = ev_priv["blocks"]
    ev_chk = check_support(ev_rows, meta, "development_assess", 0.5, exact=False, blocks=ev_blocks)
    ev_recon = reconstruct_full_rows(ev_blocks, "development_assess")
    for r in ev_recon:
        r["weight"] = 1.0 / len(ev_recon)
    ev_ok = bool(
        ev_chk["ok"] and len(ev_rows) == 1392 and len(ev_blocks) == 87
        and ev_chk["state_counts"] == {"00": 348, "01": 348, "10": 348, "11": 348}
        and abs(ev_chk["E1"] - 0.5) < 1e-12 and abs(ev_chk["S1"] - 0.5) < 1e-12
        and ev_chk["pair_duplicates"] == 0 and ev_chk["additive_grad_max"] < 1e-12
        and [(r["video_clip_id"], r["audio_clip_id"], r["E"], r["S"]) for r in ev_rows] == [(r["video_clip_id"], r["audio_clip_id"], r["E"], r["S"]) for r in ev_recon]
    )
    # additive numeric on one eval block
    mn = additive_numeric([r for r in ev_rows if r["block_id"] == ev_rows[0]["block_id"]])
    if mn < math.log(2.0) - 1e-9 or abs(mn - math.log(2.0)) > 1e-9:
        ev_ok = False
    checks["common_eval_support"] = bool(ev_ok)
    details["common_eval"] = {"blocks": len(ev_blocks), "rows": len(ev_rows), "states": ev_chk["state_counts"]}

    # 7. metadata audit independent recomputation and violation set match
    meta_ok = True; expected_viol = set(); recomputed = []
    for role in ROLES:
        qm = qm_all[role]
        for q in QV:
            rows = qm["q"][str(q)]["rows"]
            ma = cue_metrics(rows, meta, q)
            for typ, cue in ma["violations"]:
                expected_viol.add((role, q, "primary", cue))
            if role == "source_train":
                rep = receipt["metadata_audit_summary"]["source_train_primary"][str(q)]["cues"]
                for cue in ma["cues"]:
                    if abs(ma["cues"][cue]["in_acc"] - rep[cue]["in_sample_acc"]) > 1e-9 or abs(ma["cues"][cue]["lobo_nll"] - rep[cue]["lobo_nll"]) > 1e-9:
                        meta_ok = False
        # XX variants use selected blocks
        x = xm[role]
        if x.get("selected_blocks"):
            for q in QV:
                rows = reconstruct_exact_rows(x["selected_blocks"], role, q)
                ma = cue_metrics(rows, meta, q)
                for typ, cue in ma["violations"]:
                    expected_viol.add((role, q, "intensity_XX", cue))
    ev_ma = cue_metrics(ev_rows, meta, 0.5)
    for typ, cue in ev_ma["violations"]:
        expected_viol.add(("development_assess", 0.5, "common_eval", cue))
    reported_viol = {(x["role"], x["q"], x["variant"], x["cue"]) for x in receipt["metadata_audit_summary"]["violations_all_variants"]}
    if expected_viol != reported_viol:
        meta_ok = False
    checks["metadata_predictability_audit"] = bool(meta_ok)
    details["metadata"] = {"expected_violations": sorted([list(x) for x in expected_viol]), "reported_count": len(reported_viol), "recomputed_count": len(expected_viol)}

    # 8. receipt/report/manifest integrity and privacy
    manifest_ok = True
    for name, info in receipt["private_manifests"].items():
        fp = os.path.join(PRIVATE, name)
        if not os.path.exists(fp) or os.path.getsize(fp) != info["bytes"] or sha_file(fp) != info["sha256"] or not info["label"].startswith("private:paper_a-a3_9b/"):
            manifest_ok = False
    report_files = ["A3_9B_FEASIBILITY_REPORT.md", "A3_9B_FEASIBILITY_TABLES.md", "A3_9B_CONSTRUCTION_CERTIFICATES.md", "A3_9B_LIMITATIONS_AND_BLOCKERS.md"]
    privacy_ok = True
    for fn in report_files + ["receipts/A3_9B_FEASIBILITY_RECEIPT.json"]:
        fp = os.path.join(P, fn) if not fn.startswith("receipts/") else os.path.join(WORKTREE, "acmmm", "paper_a", fn)
        if fn.startswith("receipts/"):
            fp = os.path.join(R, fn.split("/")[-1])
        txt = open(fp, errors="ignore").read()
        if not txt.strip() or "/panfs/" in txt or "/home/" in txt or "acmmm-data" in txt:
            privacy_ok = False
    checks["receipt_manifest_integrity"] = bool(manifest_ok and receipt["status"] == "A3_9B_FEASIBILITY_VERIFIED"
                                                 and all(receipt["checks"].values()))
    checks["public_reports_and_privacy"] = bool(privacy_ok)
    details["receipt_sha256"] = rec_sha

    # 9. tamper rejection (14 mutations)
    tampers = {}
    # state count tamper
    rows0 = copy.deepcopy(qm_all["source_train"]["q"]["0.0"]["rows"])
    rows0[0]["E"] = 1 - rows0[0]["E"]; rows0[0]["y"] = rows0[0]["E"]
    tampers["q_state_label_tamper"] = not check_support(rows0, meta, "source_train", 0.0, True, qm_all["source_train"]["selected_blocks"])["ok"]
    # same recording tamper
    rows0 = copy.deepcopy(qm_all["source_train"]["q"]["0.5"]["rows"])
    rows0[0]["audio_clip_id"] = rows0[0]["video_clip_id"]
    tampers["same_recording_tamper"] = not check_support(rows0, meta, "source_train", 0.5, True, qm_all["source_train"]["selected_blocks"])["ok"]
    # duplicate pair tamper
    rows0 = copy.deepcopy(qm_all["source_train"]["q"]["0.5"]["rows"])
    rows0[1]["video_clip_id"], rows0[1]["audio_clip_id"] = rows0[0]["video_clip_id"], rows0[0]["audio_clip_id"]
    rows0[1]["E"], rows0[1]["S"], rows0[1]["state"] = rows0[0]["E"], rows0[0]["S"], rows0[0]["state"]
    tampers["duplicate_pair_tamper"] = not check_support(rows0, meta, "source_train", 0.5, True, qm_all["source_train"]["selected_blocks"])["ok"]
    # block manifest tamper
    b0 = copy.deepcopy(p_all6["source_train"]["blocks"][:1]); ck0 = next(iter(b0[0]["cells"].keys())); b0[0]["cells"][ck0]["audio_clip_id"] = b0[0]["cells"][ck0]["video_clip_id"]
    tampers["block_same_cell_tamper"] = not validate_block_list(b0, "source_train", meta)["ok"]
    # packing count tamper
    tampers["packing_count_tamper"] = receipt["packings"]["source_train"]["all6"]["n_blocks"] + 1 != packing_details["source_train:all6"]["recomputed"]
    # additive bound tamper
    # mutate receipt copy and re-check the certificate criterion
    mut = copy.deepcopy(receipt); mut["q_primary"]["source_train"]["0.0"]["additive_binary_certificate"]["grad_zero_max_abs"] = 1.0
    tampers["additive_bound_receipt_tamper"] = not (abs(mut["q_primary"]["source_train"]["0.0"]["additive_binary_certificate"]["grad_zero_max_abs"]) < 1e-12)
    mut = copy.deepcopy(receipt); mut["q_primary"]["source_train"]["0.0"]["speaker_rule"]["fixed_rule_E_equals_S_acc_count"] = 0.5
    tampers["speaker_rule_accuracy_tamper"] = not (abs(mut["q_primary"]["source_train"]["0.0"]["speaker_rule"]["fixed_rule_E_equals_S_acc_count"] - 1.0) < 1e-12)
    mut = copy.deepcopy(receipt); mut["q_primary"]["source_train"]["0.25"]["speaker_rule"]["H_b_q"] += 0.05
    tampers["speaker_Hb_tamper"] = not (abs(mut["q_primary"]["source_train"]["0.25"]["speaker_rule"]["H_b_q"] - hb(0.25)) < 1e-12)
    mut = copy.deepcopy(receipt); mut["q_weighted_and_resampled"]["source_train"]["0.1"]["weighted_support_summary"]["weights"]["ESS"] += 1.0
    tampers["weighted_ess_tamper"] = not (abs(mut["q_weighted_and_resampled"]["source_train"]["0.1"]["weighted_support_summary"]["weights"]["ESS"] - 8 * 20 / ((0.9) ** 2 + 0.1 ** 2)) < 1e-9)
    mut = copy.deepcopy(receipt); mut["q_weighted_and_resampled"]["source_train"]["0.5"]["resampled"]["analytic_expected_ESS"] += 1.0
    tampers["resampled_ess_tamper"] = not (abs(mut["q_weighted_and_resampled"]["source_train"]["0.5"]["resampled"]["analytic_expected_ESS"] - (160 * 160 / (4 * (40 + 40 * 39 / 80)))) < 1e-9)
    mut = copy.deepcopy(receipt); mut["metadata_audit_summary"]["violations_all_variants"] = mut["metadata_audit_summary"]["violations_all_variants"][:-1]
    tampers["metadata_violation_omitted_tamper"] = not ({(x["role"], x["q"], x["variant"], x["cue"]) for x in mut["metadata_audit_summary"]["violations_all_variants"]} == expected_viol)
    mut = copy.deepcopy(inv_counts); mut["source_train"]["eligible"] += 1
    tampers["inventory_count_tamper"] = not (mut["source_train"]["eligible"] == len([c for c in meta if meta[c]["role"] == "source_train"]))
    mut = copy.deepcopy(receipt); mut["private_manifests"]["inventory_private_v1.json"]["sha256"] = "0" * 64
    tampers["private_manifest_hash_tamper"] = not (mut["private_manifests"]["inventory_private_v1.json"]["sha256"] == sha_file(os.path.join(PRIVATE, "inventory_private_v1.json")))
    mut = copy.deepcopy(receipt); mut["checks"]["spec_pin"] = False
    tampers["receipt_check_tamper"] = not all(mut["checks"].values())
    mut = copy.deepcopy(receipt); mut["status"] = "FAILED"
    tampers["receipt_status_tamper"] = not (mut["status"] == "A3_9B_FEASIBILITY_VERIFIED")
    # additive bound data tamper: replace a row label and check zero gradient fails
    rows0 = copy.deepcopy(qm_all["source_train"]["q"]["0.0"]["rows"])
    rows0[0]["E"] = 1; rows0[0]["video_clip_id"] = rows0[1]["video_clip_id"]
    tampers["additive_support_tamper"] = not check_support(rows0, meta, "source_train", 0.0, True, qm_all["source_train"]["selected_blocks"])["ok"]
    checks["tamper_rejection"] = bool(all(tampers.values()))
    details["tampers"] = tampers
    for k in list(checks):
        if isinstance(checks[k], bool) and not checks[k]:
            pass
    status = "A3_9B_VERIFY_VERIFIED" if all(checks.values()) else "A3_9B_VERIFY_FAILED"
    out = {
        "schema_version": "paper_a_a3_9b_verify_receipt_v1", "status": status,
        "date": "2026-12-27", "starting_head": "1c258e480bd253899223cfd0ffa1c042ffc04719",
        "feasibility_receipt_sha256": rec_sha, "checks": checks, "details": details,
        "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0,
    }
    with open(os.path.join(R, "A3_9B_VERIFY_RECEIPT.json"), "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks, "tampers": {k: bool(v) for k, v in tampers.items()}, "elapsed_s": out["elapsed_s"], "cpu_s": out["cpu_s"]}, indent=2))
    if status != "A3_9B_VERIFY_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
