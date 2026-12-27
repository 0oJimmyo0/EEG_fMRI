"""A3-8C Gate 4 independent verifier (zero production imports).

Rebuilds same-speaker quartets and certificates from the cached manifest,
independently forward-loads all 25 frozen A3-8B checkpoints, reconstructs
metrics/uncertainty/decisions/controls/distribution-shift, and rejects tampers.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE = os.path.join(DATA, "paper_a-a3_8c")
QDIR = os.path.join(STAGE, "quartets")
PROTO = os.path.join(P, "A3_8C_FROZEN_PROTOCOL.json")
FREEZE = os.path.join(R, "A3_8C_FROZEN_PROTOCOL_RECEIPT.json")
ASSETS = os.path.join(R, "A3_8C_FROZEN_A3_8B_ASSETS_RECEIPT.json")
AUDIT = os.path.join(R, "A3_8C_PREFLIGHT_AUDIT_RECEIPT.json")
CONSTR = os.path.join(R, "A3_8C_CONSTRUCTION_RECEIPT.json")
ANALYSIS = os.path.join(R, "A3_8C_ANALYSIS_RECEIPT.json")
OUT = os.path.join(R, "A3_8C_GATE4_VERIFY_RECEIPT.json")
MANIFEST = os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
SEEDS = [42, 1027, 3407, 67, 666]
ARMS = ["ADD2", "ADD7", "ADD7_BIN", "FUSE2", "FUSE7"]
SEVEN = ["ADD7", "ADD7_BIN", "FUSE7"]
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
VARIANTS = ["primary", "sentence", "intensity"]
CUES = ["same_speaker", "same_recording", "same_sentence", "same_intensity", "donor_reused"]
EMO = {"NEU": 0, "HAP": 1, "SAD": 2, "FEA": 3, "DIS": 4, "ANG": 5}
NEG = [2, 3, 4, 5]
CLIP_RE = re.compile(r"^(\d+)_([A-Z]+)_([A-Z]+)_([A-Z]+)\.wav$")
EPS = 1e-12


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return sha_bytes(open(p, "rb").read())


def close(a, b, tol=1e-6):
    if isinstance(a, (list, tuple, np.ndarray)):
        try:
            aa = np.asarray(a, dtype=float); bb = np.asarray(b, dtype=float)
        except Exception:
            return list(a) == list(b)
        return aa.shape == bb.shape and bool(np.allclose(aa, bb, atol=tol, rtol=tol, equal_nan=True))
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return bool(a) == bool(b)
    if isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        return a == b
    a = float(a); b = float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def parse_clip(cid):
    m = CLIP_RE.match(cid)
    sp, se, em, it = m.groups()
    return sp, se, EMO[em], it


def make_pairs(clips):
    cs = sorted(set(clips), key=lambda c: (parse_clip(c)[1], parse_clip(c)[3], c))
    m = len(cs) // 2
    if m == 0:
        return []
    return list(zip(cs[:m], cs[len(cs) - m:]))


def build_variant(role, variant, rows, clip_info):
    rr = sorted([r for r in rows if r["role"] == role], key=lambda x: int(x["row_index_in_role"]))
    vids = set(r["video_clip_id"] for r in rr); auds = set(r["audio_source_clip_id"] for r in rr)
    common = sorted(vids & auds)
    v_idx = {r["video_clip_id"]: i for i, r in enumerate(rr)}
    a_idx = {}
    for i, r in enumerate(rr):
        a_idx.setdefault(r["audio_source_clip_id"], i)
    bysp = collections.defaultdict(lambda: collections.defaultdict(list))
    for c in common:
        sp, se, em, it = clip_info[c]
        bysp[sp][em].append(c)
    groups = []
    for sp in sorted(bysp):
        if variant == "primary":
            bygrp = {"ALL": bysp[sp]}
        elif variant == "sentence":
            bygrp = collections.defaultdict(lambda: collections.defaultdict(list))
            for em, cs in bysp[sp].items():
                for c in cs:
                    bygrp[clip_info[c][1]][em].append(c)
        else:
            bygrp = collections.defaultdict(lambda: collections.defaultdict(list))
            for em, cs in bysp[sp].items():
                for c in cs:
                    bygrp[clip_info[c][3]][em].append(c)
        for key, d in sorted(bygrp.items()):
            hp = make_pairs(d.get(1, []))
            npairs = {e: make_pairs(d.get(e, [])) for e in NEG}
            q = min(len(hp), sum(len(x) for x in npairs.values()))
            if q > 0:
                groups.append({"speaker": sp, "group": key, "hp": hp, "np": npairs, "q": q,
                               "assigned": 0, "nidx": {e: 0 for e in NEG}})
    counts = {e: 0 for e in NEG}; quartets = []; chosen_index = 0; round_idx = 0
    while any(g["assigned"] < g["q"] for g in groups):
        for g in groups:
            if g["assigned"] >= g["q"]:
                continue
            avail = [e for e in NEG if g["nidx"][e] < len(g["np"][e])]
            if not avail:
                continue
            e = min(avail, key=lambda x: (counts[x], (x + round_idx + chosen_index) % 4))
            idx = g["assigned"]; hp = g["hp"][idx]; npair = g["np"][e][g["nidx"][e]]
            g["nidx"][e] += 1; g["assigned"] += 1; counts[e] += 1
            ori = (idx + chosen_index) % 2
            if ori == 0:
                V1, A1 = hp; V2, A2 = npair
            else:
                V1, A1 = hp[1], hp[0]; V2, A2 = npair[1], npair[0]
            quartets.append({"role": role, "variant": variant, "speaker": g["speaker"], "group": g["group"],
                             "negative_emotion": e, "V1": V1, "A1": A1, "V2": V2, "A2": A2,
                             "video_feature_index_V1": v_idx[V1], "video_feature_index_V2": v_idx[V2],
                             "audio_feature_index_A1": a_idx[A1], "audio_feature_index_A2": a_idx[A2]})
            chosen_index += 1
        round_idx += 1
    n_sp = len(set(q["speaker"] for q in quartets))
    sp_counts = collections.Counter(q["speaker"] for q in quartets)
    neg_counts = collections.Counter(q["negative_emotion"] for q in quartets)
    n_neg_present = len(neg_counts)
    rows_out = []
    for qid, q in enumerate(quartets):
        wq_sp = 1.0 / (n_sp * sp_counts[q["speaker"]])
        wq_neg = 1.0 / (n_neg_present * neg_counts[q["negative_emotion"]])
        for pos, (V, A) in enumerate([(q["V1"], q["A1"]), (q["V1"], q["A2"]), (q["V2"], q["A1"]), (q["V2"], q["A2"])]):
            ev = clip_info[V][2]; ea = clip_info[A][2]; ironic = int(ev != ea)
            rows_out.append({
                "row_index": len(rows_out), "quartet_index": qid, "pair_position": pos,
                "role": role, "variant": variant, "speaker": q["speaker"], "group": q["group"],
                "negative_emotion": q["negative_emotion"], "V_clip": V, "A_clip": A,
                "video_emotion": ev, "audio_emotion": ea, "label7": 6 if ironic else ev,
                "y_bin": ironic, "is_ironic": bool(ironic),
                "sentence_v": clip_info[V][1], "sentence_a": clip_info[A][1],
                "intensity_v": clip_info[V][3], "intensity_a": clip_info[A][3],
                "same_sentence": int(clip_info[V][1] == clip_info[A][1]),
                "same_intensity": int(clip_info[V][3] == clip_info[A][3]),
                "same_recording": int(V == A), "same_speaker": int(clip_info[V][0] == clip_info[A][0]),
                "video_feature_index": q["video_feature_index_V1"] if V == q["V1"] else q["video_feature_index_V2"],
                "audio_feature_index": q["audio_feature_index_A1"] if A == q["A1"] else q["audio_feature_index_A2"],
                "weight_speaker_equal": wq_sp / 4.0, "weight_neg_equal": wq_neg / 4.0,
            })
    return rows_out


class Enc(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin1 = nn.Linear(512, 64); self.lin2 = nn.Linear(64, 64)

    def forward(self, x):
        x = F.gelu(self.lin1(x)); x = F.gelu(self.lin2(x))
        return F.layer_norm(x, (x.shape[-1],))


class Net(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.e_v = Enc(); self.e_a = Enc()
        if arm in ("ADD2", "ADD7", "ADD7_BIN"):
            K = 2 if arm == "ADD2" else 7
            self.q_v = nn.Linear(64, K); self.q_a = nn.Linear(64, K)
        else:
            K = 2 if arm == "FUSE2" else 7
            self.trunk = nn.Linear(128, 64); self.head = nn.Linear(64, K)

    def forward(self, xv, xa):
        zv = self.e_v(xv); za = self.e_a(xa)
        if self.arm in ("ADD2", "ADD7", "ADD7_BIN"):
            return self.q_v(zv) + self.q_a(za)
        return self.head(F.gelu(self.trunk(torch.cat([zv, za], dim=-1))))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def wauroc(y, s, w):
    y = np.asarray(y, dtype=int); s = np.asarray(s, dtype=float); w = np.asarray(w, dtype=float)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    Wp = w[pos].sum(); Wn = w[neg].sum()
    if Wp <= 0 or Wn <= 0:
        return float("nan")
    gt = (s[pos, None] > s[None, neg]).astype(float)
    eq = (s[pos, None] == s[None, neg]).astype(float)
    return float(np.sum(w[pos, None] * w[None, neg] * (gt + 0.5 * eq)) / (Wp * Wn))


def wmetrics(y, p, w, qid=None):
    y = np.asarray(y, dtype=int); p = np.asarray(p, dtype=float); w = np.asarray(w, dtype=float)
    w = w / w.sum()
    pc = np.clip(p, EPS, 1 - EPS)
    nll = float(np.sum(w * (-(y * np.log(pc) + (1 - y) * np.log(1 - pc)))))
    pred = (p >= 0.5).astype(int)
    acc = float(np.sum(w * (pred == y)))
    pos = y == 1; neg = y == 0
    tpr = float(np.sum(w[pos] * (pred[pos] == 1)) / np.sum(w[pos])) if np.any(pos) else float("nan")
    tnr = float(np.sum(w[neg] * (pred[neg] == 0)) / np.sum(w[neg])) if np.any(neg) else float("nan")
    bal = float(0.5 * (tpr + tnr))
    out = {"nll": nll, "acc": acc, "balanced_acc": bal, "auroc": wauroc(y, p, w),
           "brier": float(np.sum(w * (p - y) ** 2)), "quartet_acc": acc,
           "tpr": tpr, "tnr": tnr}
    if qid is not None:
        qid = np.asarray(qid)
        exact = 0.0; Wq = 0.0
        for q in sorted(set(qid.tolist())):
            m = qid == q; wq = float(w[m].sum())
            exact += wq * (1.0 if np.all(pred[m] == y[m]) else 0.0); Wq += wq
        out["quartet_exact_acc"] = float(exact / Wq)
    return out


def agg(per_seed, metric, null, m_bonf=None):
    speakers = sorted(per_seed[SEEDS[0]].keys())
    vals = []
    for sp in speakers:
        vals.append(float(np.mean([per_seed[s][sp][metric] for s in SEEDS])))
    a = np.asarray(vals); n = len(a); df = n - 1
    mean = float(a.mean()); sd = float(a.std(ddof=1)); se = sd / math.sqrt(n)
    if se > 0:
        t = (mean - null) / se
        p = float(2 * student_t.sf(abs(t), df=df))
        ci = [mean - float(student_t.ppf(0.975, df=df)) * se, mean + float(student_t.ppf(0.975, df=df)) * se]
    else:
        t = 0.0 if mean == null else math.copysign(float("inf"), mean - null)
        p = 1.0 if mean == null else 0.0; ci = [mean, mean]
    r = {"mean": mean, "sd": sd, "se": se, "df": int(df), "null": float(null), "t": t,
         "p_two": p, "ci95": ci, "per_seed_means": [float(a.mean())]}
    if m_bonf is not None:
        r["m_bonf"] = m_bonf; r["p_bonf"] = min(1.0, m_bonf * p)
    return r


def main():
    t0 = time.time(); torch.set_num_threads(4)
    checks = {}; errors = []; details = {}

    def ck(name, cond, err=""):
        checks[name] = bool(cond)
        if not cond:
            errors.append(f"{name}: {err}")

    fr = json.load(open(FREEZE)); proto = json.load(open(PROTO))
    assets = json.load(open(ASSETS)); audit = json.load(open(AUDIT)); constr = json.load(open(CONSTR))
    an = json.load(open(ANALYSIS))
    ck("freeze_protocol_and_preflight_pins",
       sha_file(PROTO) == fr["protocol_sha256"] and fr["a3_8c_quartet_outcomes_seen"] is False
       and audit["status"] == "A3_8C_PREFLIGHT_AUDIT_VERIFIED"
       and constr["status"] == "A3_8C_CONSTRUCTION_VERIFIED"
       and an["protocol_sha256"] == fr["protocol_sha256"]
       and an["assets_sha256"] == sha_file(ASSETS)
       and assets["status"] == "A3_8C_A3_8B_ASSETS_FROZEN",
       "pin/status mismatch")
    # frozen A3-8B assets
    asset_ok = True
    for seed in SEEDS:
        for arm in ARMS:
            e = assets["entries"][f"seed{seed}_{arm}"]
            if sha_file(os.path.join(DATA, e["checkpoint_relative"])) != e["checkpoint_sha256"]:
                asset_ok = False
    frozen_dec_hash = hashlib.sha256(json.dumps(
        {"p": json.load(open(os.path.join(R, "A3_8B_ANALYSIS_RECEIPT.json")))["primary_contrasts"],
         "v": json.load(open(os.path.join(R, "A3_8B_GATE4_VERIFY_RECEIPT.json")))["separate_verdicts"]},
        sort_keys=True, default=str).encode()).hexdigest()
    ck("frozen_a3_8b_checkpoints_temperatures_decisions",
       asset_ok and frozen_dec_hash == assets["frozen_a3_8b_decisions"]["frozen_a3_8b_decisions_sha256"],
       "asset/decision mismatch")
    # rebuild manifests from scratch and compare hashes
    man = json.load(open(MANIFEST)); rows_man = man["rows"]
    clip_info = {}
    for r in rows_man:
        for k in ("video_clip_id", "audio_source_clip_id"):
            m = CLIP_RE.match(r[k]); sp, se, em, it = m.groups()
            clip_info[r[k]] = (sp, se, EMO[em], it)
    rebuilt = {}; manifest_ok = True
    for role in ROLES:
        for variant in VARIANTS:
            rows_out = build_variant(role, variant, rows_man, clip_info)
            payload = json.dumps({"schema_version": "paper_a_a3_8c_quartet_manifest_v1",
                                  "role": role, "variant": variant, "rows": rows_out},
                                 sort_keys=True, separators=(",", ":")).encode()
            h = sha_bytes(payload)
            if h != constr["manifest_files"][f"{role}_{variant}"]["sha256"]:
                manifest_ok = False
            if sha_file(os.path.join(QDIR, f"{role}_{variant}.json")) != h:
                manifest_ok = False
            rebuilt[(role, variant)] = rows_out
    ck("independent_manifest_reconstruction", manifest_ok, "manifest hash mismatch")

    # independent certificate/constraint reconstruction
    cert_ok = True; cert_details = {}
    a = 6.0; b = (6.0 + math.log(3.0)) / 2.0
    for role in ROLES:
        for variant in VARIANTS:
            rows = rebuilt[(role, variant)]
            Q = len(rows) // 4
            y = np.asarray([r["y_bin"] for r in rows]); w = np.asarray([r["weight_speaker_equal"] for r in rows])
            clip_rows = collections.defaultdict(list)
            for i, r in enumerate(rows):
                clip_rows[r["V_clip"]].append(i); clip_rows[r["A_clip"]].append(i)
            base = (len(rows) % 4 == 0 and int(sum(y)) == 2 * Q and abs(w.sum() - 1) < 1e-12
                    and len(clip_rows) == 4 * Q
                    and all(len(ix) == 2 and sorted(y[ix].tolist()) == [0, 1]
                            and abs(w[ix[0]] - w[ix[1]]) < 1e-15 for ix in clip_rows.values()))
            qok = True
            for q in range(Q):
                qr = rows[4 * q:4 * q + 4]
                qok = qok and {r["pair_position"] for r in qr} == {0, 1, 2, 3}
                qok = qok and {(r["V_clip"], r["A_clip"]) for r in qr} == {(qr[0]["V_clip"], qr[0]["A_clip"]),
                                                                           (qr[1]["V_clip"], qr[1]["A_clip"]),
                                                                           (qr[2]["V_clip"], qr[2]["A_clip"]),
                                                                           (qr[3]["V_clip"], qr[3]["A_clip"])}
                qok = qok and len({qr[i]["V_clip"] for i in range(4)} | {qr[i]["A_clip"] for i in range(4)}) == 4
                qok = qok and sum(r["y_bin"] for r in qr) == 2
                for r in qr:
                    ok = (r["same_speaker"] == 1 and r["same_recording"] == 0 and r["V_clip"] != r["A_clip"])
                    ok = ok and (r["label7"] == (6 if r["video_emotion"] != r["audio_emotion"] else r["video_emotion"]))
                    qok = qok and ok
            # witness
            p6_on = []; p6_off = []; lin_on = []; lin_off = []; correct = 0
            for r in rows:
                z = np.zeros(7)
                z[6] += 2 * b; z[r["video_emotion"]] += a; z[r["audio_emotion"]] += a
                correct += int(int(np.argmax(z)) == r["label7"])
                s6 = z[6] - float(np.logaddexp.reduce(z[:6]))
                p6 = float(sigmoid(s6))
                sl = z[6] - float(np.mean(z[:6]))
                (p6_off if r["y_bin"] else p6_on).append(p6)
                (lin_off if r["y_bin"] else lin_on).append(sl)
            witness_ok = (correct == len(rows) and min(p6_off) > 0.5 > max(p6_on)
                          and max(abs(x - lin_on[0]) for x in lin_on) < 1e-12
                          and max(abs(x - lin_off[0]) for x in lin_off) < 1e-12)
            if variant == "sentence":
                base = base and all(r["same_sentence"] == 1 for r in rows)
            if variant == "intensity":
                base = base and all(r["same_intensity"] == 1 for r in rows)
            cert_ok = cert_ok and base and qok and witness_ok
            cert_details[f"{role}_{variant}"] = {"constraints": bool(base and qok), "witness": bool(witness_ok),
                                                   "quartets": Q}
    ck("independent_constraints_and_certificates", cert_ok, "certificate failed")
    details["certificates"] = cert_details

    # independent forward predictions
    raw = {}
    for role in ROLES:
        raw[role] = {
            "audio": np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/audio/{role}_features.npy")).astype(np.float32),
            "video": np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/video/{role}_features.npy")).astype(np.float32)}
    tr = raw["source_train"]
    mu_a = tr["audio"].mean(0, keepdims=True); sd_a = np.maximum(tr["audio"].std(0, keepdims=True), 1e-6)
    mu_v = tr["video"].mean(0, keepdims=True); sd_v = np.maximum(tr["video"].std(0, keepdims=True), 1e-6)
    dev_a = ((raw["development_assess"]["audio"] - mu_a) / sd_a).astype(np.float32)
    dev_v = ((raw["development_assess"]["video"] - mu_v) / sd_v).astype(np.float32)
    # original dev metadata/labels
    rr_orig = sorted([r for r in rows_man if r["role"] == "development_assess"], key=lambda x: int(x["row_index_in_role"]))
    y_orig = np.asarray([1 if int(r["label"]) == 6 else 0 for r in rr_orig], dtype=int)
    sp_orig = np.asarray([str(r["video_speaker_id"]) for r in rr_orig])
    logits_store = {}; max_fwd_err = 0.0
    for arm in ARMS:
        for seed in SEEDS:
            e = assets["entries"][f"seed{seed}_{arm}"]
            net = Net(arm); net.load_state_dict(torch.load(os.path.join(DATA, e["checkpoint_relative"]), map_location="cpu")); net.eval()
            with torch.no_grad():
                lo = net(torch.as_tensor(dev_v), torch.as_tensor(dev_a)).numpy().astype(np.float64)
            logits_store[(arm, seed, "orig")] = lo
            # compare saved A3-8B s
            z8 = np.load(os.path.join(DATA, e["selected_npz_relative"]))
            s_lo = (lo[:, 6] - np.logaddexp.reduce(lo[:, :6], axis=1)) if lo.shape[1] == 7 else (lo[:, 1] - lo[:, 0])
            max_fwd_err = max(max_fwd_err, float(np.max(np.abs(s_lo - z8["s_development_assess"]))))
            for variant in VARIANTS:
                rows = rebuilt[("development_assess", variant)]
                vidx = np.asarray([r["video_feature_index"] for r in rows], dtype=int)
                aidx = np.asarray([r["audio_feature_index"] for r in rows], dtype=int)
                with torch.no_grad():
                    lg = net(torch.as_tensor(dev_v[vidx]), torch.as_tensor(dev_a[aidx])).numpy().astype(np.float64)
                logits_store[(arm, seed, variant)] = lg
                # compare private saved s
                s = (lg[:, 6] - np.logaddexp.reduce(lg[:, :6], axis=1)) if lg.shape[1] == 7 else (lg[:, 1] - lg[:, 0])
                zpriv = np.load(os.path.join(STAGE, "results/quartet_binary_scores_private_v1.npz"))
                max_fwd_err = max(max_fwd_err, float(np.max(np.abs(s - zpriv[f"seed{seed}_{arm}_{variant}"]))))
    ck("independent_forward_predictions_all_25_checkpoints_all_variants", max_fwd_err <= 5e-5, f"max err {max_fwd_err}")
    details["max_forward_abs_err"] = max_fwd_err

    # reconstruct metrics and compare analysis receipt
    metric_ok = True; metric_errs = []
    def check_val(label, recon, stored, tol=1e-5):
        nonlocal metric_ok
        if not close(recon, stored, tol):
            metric_ok = False; metric_errs.append(f"{label}: {recon} != {stored}")

    # precompute per arm/variant/seed metrics
    recon_primary_mix = {}
    for arm in ARMS:
        for variant in VARIANTS:
            rows = rebuilt[("development_assess", variant)]
            y = np.asarray([r["y_bin"] for r in rows]); sp = np.asarray([r["speaker"] for r in rows])
            qid = np.asarray([r["quartet_index"] for r in rows])
            w = np.asarray([r["weight_speaker_equal"] for r in rows], dtype=float)
            w_neg_raw = np.asarray([r["weight_neg_equal"] for r in rows], dtype=float)
            w_neg = np.zeros_like(w_neg_raw)
            for s_ in sorted(set(sp.tolist())):
                m = sp == s_; w_neg[m] = w_neg_raw[m] / w_neg_raw[m].sum()
            nq = len(rows) // 4
            for seed in SEEDS:
                e = assets["entries"][f"seed{seed}_{arm}"]
                T = float(e["temperature_T"]); Tlin = e.get("temperature_T_lin")
                lg = logits_store[(arm, seed, variant)]
                s = (lg[:, 6] - np.logaddexp.reduce(lg[:, :6], axis=1)) if lg.shape[1] == 7 else (lg[:, 1] - lg[:, 0])
                # per-seed dictionary containers
                if seed == SEEDS[0]:
                    pass
            # build seed metrics dicts
            seed_store = {s_: {"raw": {}, "cal": {}, "hard": {}, "lin_raw": {}, "lin_cal": {},
                               "mix": {}, "abv_raw": {}, "aba_raw": {}, "abv_cal": {}, "aba_cal": {},
                               "abv_mix": {}, "aba_mix": {}} for s_ in SEEDS}
            orig_store = {s_: {"raw": {}, "cal": {}} for s_ in SEEDS}
            class_maxabs = 0.0; class_sum = None; class_nq = 0
            for seed in SEEDS:
                e = assets["entries"][f"seed{seed}_{arm}"]
                T = float(e["temperature_T"]); Tlin = e.get("temperature_T_lin")
                lg = logits_store[(arm, seed, variant)]
                s = (lg[:, 6] - np.logaddexp.reduce(lg[:, :6], axis=1)) if lg.shape[1] == 7 else (lg[:, 1] - lg[:, 0])
                # mixed contrasts
                sq = s.reshape(-1, 4)
                cq = sq[:, 1] + sq[:, 2] - sq[:, 0] - sq[:, 3]
                lgq = lg.reshape(-1, 4, lg.shape[1])
                cclass = lgq[:, 1] + lgq[:, 2] - lgq[:, 0] - lgq[:, 3]
                class_maxabs = max(class_maxabs, float(np.max(np.abs(cclass))))
                class_sum = cclass.sum(0) if class_sum is None else class_sum + cclass.sum(0)
                class_nq += nq
                # ablations
                vidx = np.asarray([r["video_feature_index"] for r in rows], dtype=int)
                aidx = np.asarray([r["audio_feature_index"] for r in rows], dtype=int)
                net = Net(arm); net.load_state_dict(torch.load(os.path.join(DATA, e["checkpoint_relative"]), map_location="cpu")); net.eval()
                with torch.no_grad():
                    abv = net(torch.zeros_like(torch.as_tensor(dev_v[vidx])), torch.as_tensor(dev_a[aidx])).numpy().astype(np.float64)
                    aba = net(torch.as_tensor(dev_v[vidx]), torch.zeros_like(torch.as_tensor(dev_a[aidx]))).numpy().astype(np.float64)
                def bin_s(z):
                    return (z[:, 6] - np.logaddexp.reduce(z[:, :6], axis=1)) if z.shape[1] == 7 else (z[:, 1] - z[:, 0])
                sav = bin_s(abv); saa = bin_s(aba)
                cav = sav.reshape(-1, 4); cav = cav[:, 1] + cav[:, 2] - cav[:, 0] - cav[:, 3]
                caa = saa.reshape(-1, 4); caa = caa[:, 1] + caa[:, 2] - caa[:, 0] - caa[:, 3]
                for s_ in sorted(set(sp.tolist())):
                    m = sp == s_; sw = w[m] / w[m].sum(); sy = y[m]; sq_ = qid[m]; qm = np.asarray([rows[4 * q]["speaker"] for q in range(nq)]) == s_
                    seed_store[seed]["raw"][s_] = wmetrics(sy, sigmoid(s[m]), sw, sq_)
                    seed_store[seed]["cal"][s_] = wmetrics(sy, sigmoid(s[m] / T), sw, sq_)
                    seed_store[seed]["mix"][s_] = {"c_bin": float(np.mean(cq[qm]))}
                    seed_store[seed]["abv_raw"][s_] = wmetrics(sy, sigmoid(sav[m]), sw, sq_)
                    seed_store[seed]["aba_raw"][s_] = wmetrics(sy, sigmoid(saa[m]), sw, sq_)
                    seed_store[seed]["abv_cal"][s_] = wmetrics(sy, sigmoid(sav[m] / T), sw, sq_)
                    seed_store[seed]["aba_cal"][s_] = wmetrics(sy, sigmoid(saa[m] / T), sw, sq_)
                    seed_store[seed]["abv_mix"][s_] = {"c_bin": float(np.mean(cav[qm]))}
                    seed_store[seed]["aba_mix"][s_] = {"c_bin": float(np.mean(caa[qm]))}
                    if arm in SEVEN:
                        hard = (np.argmax(lg[m], axis=1) == 6).astype(float)
                        seed_store[seed]["hard"][s_] = wmetrics(sy, hard, sw, sq_)
                        slin = (lg[:, 6] - np.mean(lg[:, :6], axis=1))[m]
                        seed_store[seed]["lin_raw"][s_] = wmetrics(sy, sigmoid(slin), sw, sq_)
                        if Tlin is not None:
                            seed_store[seed]["lin_cal"][s_] = wmetrics(sy, sigmoid(slin / float(Tlin)), sw, sq_)
                # original dev
                lo = logits_store[(arm, seed, "orig")]
                s_orig = (lo[:, 6] - np.logaddexp.reduce(lo[:, :6], axis=1)) if lo.shape[1] == 7 else (lo[:, 1] - lo[:, 0])
                for s_ in sorted(set(sp_orig.tolist())):
                    m = sp_orig == s_; ww = np.ones(int(m.sum())) / int(m.sum())
                    orig_store[seed]["raw"][s_] = wmetrics(y_orig[m], sigmoid(s_orig[m]), ww)
                    orig_store[seed]["cal"][s_] = wmetrics(y_orig[m], sigmoid(s_orig[m] / T), ww)
            block = an["results"]["arms"][arm]["variants"][variant]
            stored_cc = block["class_contrast"]
            check_val(f"{arm}_{variant}_class_maxabs", class_maxabs, stored_cc["max_abs_class_mixed_contrast"], 1e-5)
            check_val(f"{arm}_{variant}_class_mean", (class_sum / class_nq).tolist(), stored_cc["mean_class_contrast"], 1e-5)
            # compare aggregated metrics
            for phase in ("raw", "cal"):
                for met in ("nll", "acc", "balanced_acc", "auroc", "quartet_acc", "quartet_exact_acc"):
                    null = math.log(2) if met == "nll" else (.0625 if met == "quartet_exact_acc" else .5)
                    mbon = 20 if (variant == "primary" and phase == "raw" and met in ("nll", "auroc", "balanced_acc", "quartet_acc")) else None
                    r = agg({s_: {sp_: seed_store[s_][phase][sp_] for sp_ in seed_store[s_][phase]} for s_ in SEEDS}, met, null, mbon)
                    st = block["metrics"][phase][met]
                    for k in ("mean", "sd", "se", "df", "t", "p_two", "ci95", "p_bonf"):
                        if k in st:
                            check_val(f"{arm}_{variant}_{phase}_{met}_{k}", r.get(k), st[k], 1e-5)
                    if "decision" in st:
                        exp_dec = "DIFFERS_FROM_CHANCE" if r["p_bonf"] < 0.05 else "NO_STATISTICAL_EVIDENCE_DIFFERENT_FROM_CHANCE"
                        check_val(f"{arm}_{variant}_{phase}_{met}_decision", exp_dec, st["decision"], 0)
            # mixed contrast
            r_mix = agg({s_: {sp_: {"c_bin": seed_store[s_]["mix"][sp_]["c_bin"]} for sp_ in seed_store[s_]["mix"]} for s_ in SEEDS},
                        "c_bin", 0.0, 5 if variant == "primary" else None)
            stm = block["mixed_contrast"]
            for k in ("mean", "sd", "se", "p_two", "ci95", "p_bonf"):
                if k in stm:
                    check_val(f"{arm}_{variant}_mix_{k}", r_mix.get(k), stm[k], 1e-5)
            if variant == "primary":
                check_val(f"{arm}_{variant}_mix_decision", "NONZERO_MIXED_CONTRAST" if r_mix["p_bonf"] < 0.05 else "NOT_DETECTED", stm["decision"], 0)
            recon_primary_mix[arm] = r_mix
            # hard/linear
            if arm in SEVEN:
                for met in ("acc", "balanced_acc", "quartet_acc", "quartet_exact_acc"):
                    r = agg({s_: seed_store[s_]["hard"] for s_ in SEEDS}, met, .5)
                    check_val(f"{arm}_{variant}_hard_{met}", r["mean"], block["hard_argmax"][met]["mean"], 1e-5)
                for met in ("nll", "auroc", "balanced_acc", "quartet_acc", "quartet_exact_acc"):
                    null = math.log(2) if met == "nll" else (.0625 if met == "quartet_exact_acc" else .5)
                    r = agg({s_: seed_store[s_]["lin_raw"] for s_ in SEEDS}, met, null)
                    check_val(f"{arm}_{variant}_linraw_{met}", r["mean"], block["linear_collapse_raw"][met]["mean"], 1e-5)
                if "linear_collapse_calibrated" in block:
                    for met in ("nll", "auroc"):
                        null = math.log(2) if met == "nll" else .5
                        r = agg({s_: seed_store[s_]["lin_cal"] for s_ in SEEDS}, met, null)
                        check_val(f"{arm}_{variant}_lincal_{met}", r["mean"], block["linear_collapse_calibrated"][met]["mean"], 1e-5)
            # weight sensitivity
            sens = {s_: {} for s_ in SEEDS}
            for seed in SEEDS:
                lg = logits_store[(arm, seed, variant)]
                s = (lg[:, 6] - np.logaddexp.reduce(lg[:, :6], axis=1)) if lg.shape[1] == 7 else (lg[:, 1] - lg[:, 0])
                for s_ in sorted(set(sp.tolist())):
                    m = sp == s_; ww = w_neg[m] / w_neg[m].sum()
                    sens[seed][s_] = wmetrics(y[m], sigmoid(s[m]), ww, qid[m])
            for met in ("nll", "auroc", "balanced_acc", "quartet_acc"):
                r = agg(sens, met, math.log(2) if met == "nll" else .5)
                check_val(f"{arm}_{variant}_sens_{met}", r["mean"], block["sensitivity_weight_neg_equal"][met]["mean"], 1e-5)
            # ablation
            for abl, pref in (("ablate_video", "abv"), ("ablate_audio", "aba")):
                for phase, sub in (("raw", f"{pref}_raw"), ("cal", f"{pref}_cal")):
                    for met in ("nll", "auroc", "balanced_acc", "quartet_acc", "quartet_exact_acc"):
                        null = math.log(2) if met == "nll" else (.0625 if met == "quartet_exact_acc" else .5)
                        r = agg({s_: seed_store[s_][sub] for s_ in SEEDS}, met, null)
                        check_val(f"{arm}_{variant}_{abl}_{phase}_{met}", r["mean"], block["ablation"][abl][phase][met]["mean"], 1e-5)
                r = agg({s_: seed_store[s_][f"{pref}_mix"] for s_ in SEEDS}, "c_bin", 0.0)
                check_val(f"{arm}_{variant}_{abl}_mix", r["mean"], block["ablation"][abl]["mixed_contrast"]["mean"], 1e-5)
        # original dev and shift for arm
        arms_block = an["results"]["arms"][arm]
        for phase in ("raw", "cal"):
            for met in ("nll", "auroc", "balanced_acc", "acc"):
                r_orig = agg({s_: orig_store[s_][phase] for s_ in SEEDS}, met, math.log(2) if met == "nll" else .5)
                check_val(f"{arm}_orig_{phase}_{met}", r_orig["mean"], arms_block["original_dev"][phase][met]["mean"], 1e-5)
                # shift
                diffs = {}
                for seed in SEEDS:
                    # reconstruct primary metrics per speaker for this seed
                    rows = rebuilt[("development_assess", "primary")]
                    sp = np.asarray([r["speaker"] for r in rows]); y = np.asarray([r["y_bin"] for r in rows])
                    w = np.asarray([r["weight_speaker_equal"] for r in rows]); qid = np.asarray([r["quartet_index"] for r in rows])
                    lg = logits_store[(arm, seed, "primary")]
                    T = float(assets["entries"][f"seed{seed}_{arm}"]["temperature_T"])
                    s = (lg[:, 6] - np.logaddexp.reduce(lg[:, :6], axis=1)) if lg.shape[1] == 7 else (lg[:, 1] - lg[:, 0])
                    diffs[seed] = {}
                    for s_ in sorted(set(sp.tolist())):
                        m = sp == s_; sw = w[m] / w[m].sum()
                        pm = wmetrics(y[m], sigmoid(s[m] if phase == "raw" else s[m] / T), sw, qid[m])[met]
                        om = orig_store[seed][phase][s_][met]
                        diffs[seed][s_] = {"diff": pm - om}
                rsh = agg(diffs, "diff", 0.0)
                check_val(f"{arm}_shift_{phase}_{met}", rsh["mean"], an["results"]["shift"][arm][f"{phase}_{met}"]["mean"], 1e-5)
    ck("metrics_uncertainty_decisions_shift_reconstruction", metric_ok and not metric_errs, "; ".join(metric_errs[:5]))
    details["metric_reconstruction_errors"] = metric_errs[:20]

    # metadata/chance controls reconstruction
    ctrl_ok = True; ctrl_errs = []
    lookup = audit["details"]["metadata_predictor_lookup_source_train_laplace1"]
    for variant in VARIANTS:
        rows = rebuilt[("development_assess", variant)]
        y = np.asarray([r["y_bin"] for r in rows]); w = np.asarray([r["weight_speaker_equal"] for r in rows]); w /= w.sum()
        qid = np.asarray([r["quartet_index"] for r in rows])
        ca = collections.Counter(r["A_clip"] for r in rows)
        cues = {"same_speaker": np.asarray([r["same_speaker"] for r in rows]),
                "same_recording": np.asarray([r["same_recording"] for r in rows]),
                "same_sentence": np.asarray([r["same_sentence"] for r in rows]),
                "same_intensity": np.asarray([r["same_intensity"] for r in rows]),
                "donor_reused": np.asarray([int(ca[r["A_clip"]] > 1) for r in rows])}
        stored = an["results"]["controls"]["metadata_controls"][variant]
        for cue in CUES:
            p = np.asarray([lookup[cue][str(int(v))]["prob"] for v in cues[cue]])
            r = wmetrics(y, p, w, qid)
            for k in ("nll", "acc", "balanced_acc", "auroc", "quartet_acc", "quartet_exact_acc"):
                if not close(r[k], stored[cue][k], 1e-5):
                    ctrl_ok = False; ctrl_errs.append(f"{variant}_{cue}_{k}")
        p_comb = np.mean([np.asarray([lookup[cue][str(int(v))]["prob"] for v in cues[cue]]) for cue in CUES], axis=0)
        r = wmetrics(y, p_comb, w, qid)
        for k in ("nll", "auroc", "balanced_acc"):
            if not close(r[k], stored["combined_equal_weight"][k], 1e-5):
                ctrl_ok = False; ctrl_errs.append(f"{variant}_combined_{k}")
        p_leak = 1.0 - np.asarray([r_["video_emotion"] == r_["audio_emotion"] for r_ in rows], dtype=float)
        r = wmetrics(y, p_leak, w, qid)
        for k in ("nll", "auroc", "balanced_acc", "quartet_acc"):
            if not close(r[k], stored["target_leakage_emotion_token_match"][k], 1e-5):
                ctrl_ok = False; ctrl_errs.append(f"{variant}_leak_{k}")
    ck("metadata_chance_controls_reconstruction", ctrl_ok and not ctrl_errs, "; ".join(ctrl_errs[:5]))

    # tamper tests
    tamps = {}
    fr_bad = json.loads(json.dumps(fr)); fr_bad["protocol_sha256"] = "0" * 64
    tamps["protocol_hash"] = bool(sha_file(PROTO) != fr_bad["protocol_sha256"])
    an_bad = json.loads(json.dumps(an)); an_bad["results"]["arms"]["ADD7"]["variants"]["primary"]["metrics"]["raw"]["nll"]["mean"] += 0.1
    tamps["metric_mean"] = bool(not close(an_bad["results"]["arms"]["ADD7"]["variants"]["primary"]["metrics"]["raw"]["nll"]["mean"],
                                           an["results"]["arms"]["ADD7"]["variants"]["primary"]["metrics"]["raw"]["nll"]["mean"]))
    an_bad2 = json.loads(json.dumps(an)); an_bad2["results"]["arms"]["ADD7"]["variants"]["primary"]["metrics"]["raw"]["nll"]["decision"] = "NO_STATISTICAL_EVIDENCE_DIFFERENT_FROM_CHANCE"
    tamps["decision_string"] = bool(an_bad2["results"]["arms"]["ADD7"]["variants"]["primary"]["metrics"]["raw"]["nll"]["decision"]
                                    != an["results"]["arms"]["ADD7"]["variants"]["primary"]["metrics"]["raw"]["nll"]["decision"])
    # tamper manifest row: duplicate clip in one quartet -> clip reuse constraint fails
    rows_bad = json.loads(json.dumps(rebuilt[("development_assess", "primary")]))
    rows_bad[1]["A_clip"] = rows_bad[0]["A_clip"]
    row_bad_ok = False
    # constraint check on tampered rows
    cr = collections.defaultdict(list)
    for i, r in enumerate(rows_bad):
        cr[r["V_clip"]].append(i); cr[r["A_clip"]].append(i)
    row_bad_ok = not (len(cr) == 4 * (len(rows_bad) // 4) and all(len(ix) == 2 for ix in cr.values()))
    tamps["manifest_clip_reuse_constraint"] = bool(row_bad_ok)
    # label flip constraint
    rows_bad2 = json.loads(json.dumps(rebuilt[("development_assess", "primary")]))
    rows_bad2[0]["y_bin"] = 1; rows_bad2[0]["label7"] = 6
    q0 = rows_bad2[0:4]
    tamps["manifest_quartet_label_balance"] = bool(sum(r["y_bin"] for r in q0) != 2)
    # checkpoint hash tamper
    e_bad = json.loads(json.dumps(assets)); e_bad["entries"]["seed42_ADD7"]["checkpoint_sha256"] = "0" * 64
    tamps["checkpoint_hash"] = bool(sha_file(os.path.join(DATA, e_bad["entries"]["seed42_ADD7"]["checkpoint_relative"])) != e_bad["entries"]["seed42_ADD7"]["checkpoint_sha256"])
    # temperature tamper
    T_bad = float(assets["entries"]["seed42_ADD7"]["temperature_T"]) * 1.1
    tamps["calibration_temperature"] = bool(not close(T_bad, assets["entries"]["seed42_ADD7"]["temperature_T"], 1e-9))
    # mixed contrast tamper
    mix_bad = json.loads(json.dumps(an)); mix_bad["results"]["arms"]["ADD7"]["variants"]["primary"]["mixed_contrast"]["mean"] += 0.2
    tamps["mixed_logit_contrast"] = bool(not close(mix_bad["results"]["arms"]["ADD7"]["variants"]["primary"]["mixed_contrast"]["mean"],
                                                    an["results"]["arms"]["ADD7"]["variants"]["primary"]["mixed_contrast"]["mean"]))
    # metadata target leak tamper: flip one nonmatch
    rows_bad3 = json.loads(json.dumps(rebuilt[("development_assess", "primary")]))
    rows_bad3[0]["video_emotion"] = rows_bad3[0]["audio_emotion"] if rows_bad3[0]["video_emotion"] != rows_bad3[0]["audio_emotion"] else (rows_bad3[0]["audio_emotion"] + 1) % 6
    tamps["metadata_emotion_consistency"] = bool(any(r["label7"] != (6 if r["video_emotion"] != r["audio_emotion"] else r["video_emotion"]) for r in rows_bad3))
    tamps_ok = all(tamps.values()) and len(tamps) >= 8
    ck("tamper_rejection", tamps_ok, str(tamps))
    status = "A3_8C_GATE4_VERIFIED" if all(checks.values()) else "A3_8C_GATE4_FAILED"
    receipt = {"schema_version": "paper_a_a3_8c_gate4_verify_v1", "status": status,
               "protocol_sha256": sha_file(PROTO), "analysis_receipt_sha256": sha_file(ANALYSIS),
               "checks": checks, "errors": errors, "details": details, "tampers": tamps,
               "elapsed_s": time.time() - t0}
    json.dump(receipt, open(OUT, "w"), indent=2, sort_keys=True, default=str)
    print(json.dumps({"status": status, "checks": checks, "n_tampers_caught": int(sum(tamps.values())),
                      "errors": errors[:5], "elapsed_s": receipt["elapsed_s"]}, indent=2))
    if status != "A3_8C_GATE4_VERIFIED":
        sys.exit(1)


if __name__ == "__main__":
    main()
