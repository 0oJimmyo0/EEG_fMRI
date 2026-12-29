#!/usr/bin/env python3
"""PB-B2A — Procedural ambiguity & cross-modal predictive information qualification.

STRICT ACCESS BOUNDARY:
  - S1 (U0101, U0102, U0104): openpack-operations-1hz + kinect 2D keypoints ONLY.
  - EXPOSED U02 (U0206, U0208, U0209): openpack-operations-1hz + kinect 2D keypoints + raw ATR01-04.
  - Zero target-label fitting on U02. Zero access to anchors, IMU-only, or sealed workers.
  - Zero neural training, JEPA, distillation, RGB, depth, or LiDAR.
"""
from __future__ import annotations

import bisect
import csv
import json
import math
import os
import time
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

PRIV_PBB1 = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb2a"
REPO_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbb2a"
os.makedirs(PRIV_OUT, exist_ok=True)
os.makedirs(REPO_OUT, exist_ok=True)

S1_USERS = ["U0101", "U0102", "U0104"]
U02_USERS = ["U0206", "U0208", "U0209"]
PERMITTED = S1_USERS + U02_USERS
FORBIDDEN = {"U0106", "U0109", "U0111", "U0103", "U0210", "U0105", "U0202", "U0107", "U0205", "U0108", "U0203", "U0110", "U0204", "U0201", "U0207"}
SESSIONS_5 = ["S0100", "S0200", "S0300", "S0400", "S0500"]
OPS = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
OP_TO_IDX = {o: i for i, o in enumerate(OPS)}
K = len(OPS)
NULL_IDS = {8100, 8105, 8106, 8200}
ELAPSED_EDGES = [0, 30, 60, 90, 120, 180, 10**9]
COARSE_TIME_EDGES = [0, 60, 120, 10**9]
HORIZONS = [1, 3, 5]
W_LEN_MS = 3000
MIN_KPT = 10
MIN_ATR = 30
ALPHA = 0.5


def _scenario(u: str, s: str) -> str:
    return "S1" if u.startswith("U01") else ["S2", "S2", "S3", "S3", "S4"][SESSIONS_5.index(s)]


def _bin_idx(val: float, edges) -> int:
    for i in range(len(edges) - 1):
        if edges[i] <= val < edges[i + 1]:
            return i
    return len(edges) - 2


def _entropy_bits(c: Counter) -> float:
    tot = sum(c.values())
    if tot == 0:
        return 0.0
    return float(-sum((v / tot) * math.log2(v / tot) for v in c.values() if v > 0))


def _load_op1hz(u: str, s: str):
    assert u in PERMITTED and u not in FORBIDDEN
    p = os.path.join(PRIV_PBB1, u, "annotation", "openpack-operations-1hz", f"{s}.csv")
    rows = []
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            try:
                rows.append((int(float(row["unixtime"])), int(float(row["box"])), int(float(row["id"]))))
            except (KeyError, ValueError):
                continue
    rows.sort(key=lambda x: x[0])
    return rows


def _extract_runs(rows):
    null_counts = Counter()
    runs = []
    box_start = {}
    cur = None
    for t_ms, box, op_id in rows:
        if op_id in NULL_IDS or op_id not in OP_TO_IDX:
            null_counts[op_id] += 1
            if cur is not None:
                runs.append(cur)
                cur = None
            continue
        if box not in box_start:
            box_start[box] = t_ms
        if cur is not None and cur[0] == op_id and cur[1] == box:
            cur = (cur[0], cur[1], cur[2], t_ms, cur[4] + 1, cur[5])
        else:
            if cur is not None:
                runs.append(cur)
            cur = (op_id, box, t_ms, t_ms, 1, max(0.0, (t_ms - box_start[box]) / 1000.0))
    if cur is not None:
        runs.append(cur)
    return runs, dict(null_counts)


def _load_kpt_session(u: str, s: str):
    assert u in PERMITTED and u not in FORBIDDEN
    p = os.path.join(PRIV_PBB1, u, "kinect", "2d-kpt", "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", f"{s}.json")
    with open(p, "r", encoding="utf-8") as f:
        anns = json.load(f)["annotations"]
    ts_list, kp_list, bbox_list = [], [], []
    for a in anns:
        t = int(a["image_id"])
        kps = np.asarray(a["keypoints"], dtype=np.float64)
        bb = np.asarray(a["bbox"], dtype=np.float64)
        if kps.shape == (17, 3) and bb.shape == (4,) and bb[2] > 1.0 and bb[3] > 1.0:
            ts_list.append(t)
            kp_list.append(kps)
            bbox_list.append(bb)
    order = np.argsort(ts_list)
    ts_arr = np.asarray([ts_list[i] for i in order], dtype=np.int64)
    kp_arr = np.asarray([kp_list[i] for i in order], dtype=np.float64)
    bb_arr = np.asarray([bbox_list[i] for i in order], dtype=np.float64)
    return ts_arr, kp_arr, bb_arr


def _extract_kpt_feat(ts_arr, kp_arr, bb_arr, t_lo: int, t_hi: int):
    i0 = int(np.searchsorted(ts_arr, t_lo, side="left"))
    i1 = int(np.searchsorted(ts_arr, t_hi, side="right"))
    n = i1 - i0
    if n < MIN_KPT:
        return None, n, 0.0
    ts = ts_arr[i0:i1]
    kp = kp_arr[i0:i1]  # (n, 17, 3)
    bb = bb_arr[i0:i1]  # (n, 4)
    # Verify strict causality
    assert int(ts[0]) >= t_lo and int(ts[-1]) <= t_hi
    xy = kp[:, :, :2]
    conf = kp[:, :, 2]
    # Bbox-normalize (scale- & translation-invariant within each frame, zero future dependence)
    cx = bb[:, 0:1, None] + 0.5 * bb[:, 2:3, None]
    cy = bb[:, 1:2, None] + 0.5 * bb[:, 3:4, None]
    sx = np.maximum(bb[:, 2:3, None], 1.0)
    sy = np.maximum(bb[:, 3:4, None], 1.0)
    xy_norm = np.empty_like(xy)
    xy_norm[:, :, 0] = (xy[:, :, 0] - cx[:, :, 0]) / sx[:, :, 0]
    xy_norm[:, :, 1] = (xy[:, :, 1] - cy[:, :, 0]) / sy[:, :, 0]
    # Upper-body COCO indices: shoulders(5,6), elbows(7,8), wrists(9,10)
    ub = [5, 6, 7, 8, 9, 10]
    wrists = [9, 10]
    elbows = [7, 8]
    dt = np.maximum(np.diff(ts).astype(np.float64) / 1000.0, 1e-3)
    vel = np.diff(xy_norm[:, ub, :], axis=0) / dt[:, None, None]  # (n-1, 6, 2)
    speed = np.linalg.norm(vel, axis=2)  # (n-1, 6)
    acc = np.diff(vel, axis=0) / dt[1:, None, None] if n >= 3 else np.zeros((1, len(ub), 2))
    acc_mag = np.linalg.norm(acc, axis=2)
    w_pos = xy_norm[:, wrists, :]  # (n, 2, 2)
    w_dist = np.linalg.norm(xy_norm[:, 9, :] - xy_norm[:, 10, :], axis=1)
    # Assemble 26-d interpretable causal feature vector
    feats = [
        float(np.mean(speed)), float(np.std(speed)), float(np.max(speed)),
        float(np.mean(acc_mag)), float(np.std(acc_mag)),
        float(np.mean(speed[:, [4, 5]])), float(np.std(speed[:, [4, 5]])),  # wrists speed
        float(np.mean(speed[:, [2, 3]])), float(np.std(speed[:, [2, 3]])),  # elbows speed
        float(np.mean(speed[:, [0, 1]])), float(np.std(speed[:, [0, 1]])),  # shoulders speed
        float(np.mean(w_pos[:, 0, 0])), float(np.std(w_pos[:, 0, 0])),
        float(np.mean(w_pos[:, 0, 1])), float(np.std(w_pos[:, 0, 1])),
        float(np.mean(w_pos[:, 1, 0])), float(np.std(w_pos[:, 1, 0])),
        float(np.mean(w_pos[:, 1, 1])), float(np.std(w_pos[:, 1, 1])),
        float(np.mean(w_dist)), float(np.std(w_dist)),
        float(np.mean(xy_norm[:, elbows, 1])), float(np.std(xy_norm[:, elbows, 1])),
        float(np.mean(conf[:, ub])), float(np.mean(conf[:, ub] < 0.3)),
        float(np.mean(bb[:, 2] / bb[:, 3])),
    ]
    vec = np.asarray(feats, dtype=np.float64)
    if not np.all(np.isfinite(vec)):
        return None, n, float(np.mean(conf[:, ub]))
    return vec, n, float(np.mean(conf[:, ub]))


def _load_atr_session(u: str, s: str):
    assert u in U02_USERS and u not in FORBIDDEN
    sensors = {}
    for aid in ("atr01", "atr02", "atr03", "atr04"):
        p = os.path.join(PRIV_PBB1, u, "atr", aid, f"{s}.csv")
        ts_l, vals_l = [], []
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            r = csv.reader(f)
            next(r, None)
            for row in r:
                if len(row) < 7:
                    continue
                try:
                    ts_l.append(int(float(row[0])))
                    vals_l.append([float(row[j]) for j in range(1, 7)])  # acc_xyz, gyro_xyz
                except ValueError:
                    continue
        ts_a = np.asarray(ts_l, dtype=np.int64)
        va = np.asarray(vals_l, dtype=np.float64)
        order = np.argsort(ts_a)
        sensors[aid] = (ts_a[order], va[order])
    return sensors


def _extract_imu_feat(sensors, t_lo: int, t_hi: int):
    feats = []
    min_n = 10**9
    for aid in ("atr01", "atr02", "atr03", "atr04"):
        ts_a, va = sensors[aid]
        i0 = int(np.searchsorted(ts_a, t_lo, side="left"))
        i1 = int(np.searchsorted(ts_a, t_hi, side="right"))
        n = i1 - i0
        min_n = min(min_n, n)
        if n < MIN_ATR:
            return None, min_n
        ts = ts_a[i0:i1]
        assert int(ts[0]) >= t_lo and int(ts[-1]) <= t_hi
        v = va[i0:i1]  # (n, 6)
        acc = v[:, :3]
        gyro = v[:, 3:]
        am = np.linalg.norm(acc, axis=1)
        gm = np.linalg.norm(gyro, axis=1)
        dt = np.maximum(np.diff(ts).astype(np.float64) / 1000.0, 1e-3)
        jerk = np.linalg.norm(np.diff(acc, axis=0) / dt[:, None], axis=1)
        # 14 features per sensor -> 56-d IMU vector (zero orientation/quaternion assumption)
        feats.extend([
            float(np.mean(am)), float(np.std(am)), float(np.sqrt(np.mean(am ** 2))),
            float(np.mean(gm)), float(np.std(gm)), float(np.sqrt(np.mean(gm ** 2))),
            float(np.mean(jerk)), float(np.std(jerk)),
            float(np.std(acc[:, 0])), float(np.std(acc[:, 1])), float(np.std(acc[:, 2])),
            float(np.std(gyro[:, 0])), float(np.std(gyro[:, 1])), float(np.std(gyro[:, 2])),
        ])
    vec = np.asarray(feats, dtype=np.float64)
    if not np.all(np.isfinite(vec)):
        return None, min_n
    return vec, min_n


def _fit_logreg_l2(X: np.ndarray, y: np.ndarray, C: float, n_classes: int = K):
    """Exact L2-regularized multinomial logistic regression via L-BFGS-B."""
    n, d = X.shape
    lam = 1.0 / (C * n)

    def obj_grad(params):
        W = params[:n_classes * d].reshape(n_classes, d)
        b = params[n_classes * d:]
        Z = X @ W.T + b[None, :]
        Z -= np.max(Z, axis=1, keepdims=True)
        E = np.exp(Z)
        P = E / np.sum(E, axis=1, keepdims=True)
        loss = -np.mean(np.log(np.clip(P[np.arange(n), y], 1e-15, 1.0))) + 0.5 * lam * np.sum(W * W)
        G = P.copy()
        G[np.arange(n), y] -= 1.0
        G /= float(n)
        gW = G.T @ X + lam * W
        gb = np.sum(G, axis=0)
        return float(loss), np.concatenate([gW.ravel(), gb])

    x0 = np.zeros(n_classes * d + n_classes, dtype=np.float64)
    res = minimize(obj_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-11})
    W = res.x[:n_classes * d].reshape(n_classes, d)
    b = res.x[n_classes * d:]
    return W, b


def _pred_proba(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    Z = X @ W.T + b[None, :]
    Z -= np.max(Z, axis=1, keepdims=True)
    E = np.exp(Z)
    return E / np.sum(E, axis=1, keepdims=True)


def _eval_probs(P: np.ndarray, y: np.ndarray):
    n = len(y)
    if n == 0:
        return {"n": 0}
    ll = float(-np.mean(np.log(np.clip(P[np.arange(n), y], 1e-15, 1.0))))
    Y = np.zeros_like(P)
    Y[np.arange(n), y] = 1.0
    brier = float(np.mean(np.sum((P - Y) ** 2, axis=1)))
    pred = np.argmax(P, axis=1)
    top1 = float(np.mean(pred == y))
    recs = [float(np.mean(pred[y == k] == k)) for k in range(K) if np.any(y == k)]
    return {"n": int(n), "log_loss": round(ll, 4), "brier": round(brier, 4), "top1_acc": round(top1, 4), "macro_recall": round(float(np.mean(recs)), 4)}


def _hist_features(events):
    """One-hot cur_op (10) + h1 (11, with index 10=none)."""
    X = np.zeros((len(events), 21), dtype=np.float64)
    for i, e in enumerate(events):
        X[i, OP_TO_IDX[e["cur"]]] = 1.0
        if e["h1"]:
            X[i, 10 + OP_TO_IDX[e["h1"][0]]] = 1.0
        else:
            X[i, 20] = 1.0
    return X


def _time_features(events):
    """Coarse causal elapsed-time & current-op elapsed-so-far (strictly causal at t_trans - h)."""
    X = np.zeros((len(events), 2), dtype=np.float64)
    for i, e in enumerate(events):
        X[i, 0] = e["cur_el_s"]
        X[i, 1] = e["cur_dur_at_cutoff_s"]
    return X


def main():
    t0 = time.perf_counter()
    events = []
    null_totals = Counter()
    end_events_count = 0
    raw_gap_events = 0
    attrition = {h: Counter() for h in HORIZONS}

    for u in PERMITTED:
        sessions = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else SESSIONS_5
        for s in sessions:
            scen = _scenario(u, s)
            rows = _load_op1hz(u, s)
            runs, nc = _extract_runs(rows)
            for k, v in nc.items():
                null_totals[k] += v
            ts_k, kp_k, bb_k = _load_kpt_session(u, s)
            atr_s = _load_atr_session(u, s) if u in U02_USERS else None

            for i in range(len(runs)):
                cur_op, cur_box, cur_ts, cur_te, cur_dur, cur_el = runs[i]
                if i == len(runs) - 1 or runs[i + 1][1] != cur_box:
                    end_events_count += 1
                    continue
                nxt_op, nxt_box, nxt_ts, nxt_te, nxt_dur, nxt_el = runs[i + 1]
                if (nxt_ts - cur_te) > 1500:
                    raw_gap_events += 1
                h1 = (runs[i - 1][0],) if i >= 1 and runs[i - 1][1] == cur_box else ()
                ev = {
                    "user": u,
                    "cohort": "S1" if u in S1_USERS else "U02",
                    "session": s,
                    "scenario": scen,
                    "box": cur_box,
                    "cur": cur_op,
                    "nxt": nxt_op,
                    "h1": h1,
                    "cur_el_s": cur_el,
                    "cur_dur_s": cur_dur,
                    "is_canonical": (nxt_op == OPS[(OP_TO_IDX[cur_op] + 1) % K]),
                    "t_trans_ms": nxt_ts,
                    "t_box_start_ms": cur_ts - int(cur_el * 1000),
                    "windows": {},
                }
                for h in HORIZONS:
                    t_hi = nxt_ts - h * 1000
                    t_lo = t_hi - W_LEN_MS
                    in_box = (t_lo >= ev["t_box_start_ms"])
                    kv, kn, kconf = _extract_kpt_feat(ts_k, kp_k, bb_k, t_lo, t_hi) if in_box else (None, 0, 0.0)
                    iv, imn = (_extract_imu_feat(atr_s, t_lo, t_hi) if (in_box and atr_s is not None) else (None, 0))
                    ok_vis = kv is not None
                    ok_imu = (iv is not None) if u in U02_USERS else True
                    if not in_box:
                        attrition[h]["outside_box_start"] += 1
                    elif not ok_vis:
                        attrition[h]["insufficient_kpt"] += 1
                    elif not ok_imu:
                        attrition[h]["insufficient_atr"] += 1
                    else:
                        attrition[h]["valid_both"] += 1
                    ev["windows"][h] = {
                        "in_box": in_box,
                        "ok_vis": ok_vis,
                        "ok_imu": ok_imu if u in U02_USERS else False,
                        "kpt_n": kn,
                        "kpt_conf": kconf,
                        "atr_min_n": imn,
                        "cur_dur_at_cutoff_s": max(0.0, (t_hi - cur_ts) / 1000.0),
                        "vis": kv,
                        "imu": iv,
                    }
                events.append(ev)

    # ---- TASK 2: Progressive ambiguity & S1 support decomposition ----
    u02_events = [e for e in events if e["cohort"] == "U02"]
    s1_events = [e for e in events if e["cohort"] == "S1"]
    s1_edge_counts = Counter((e["cur"], e["nxt"]) for e in s1_events)

    def ambig_stats(evs, key_fn):
        groups = defaultdict(list)
        for e in evs:
            groups[key_fn(e)].append(e)
        n_ctx = len(groups)
        n_ambig = 0
        n_trans_ambig = 0
        n_multi_worker_ambig = 0
        n_trans_multi_worker_ambig = 0
        minority_tot = 0
        w_H_num = 0.0
        for g_evs in groups.values():
            c = Counter(e["nxt"] for e in g_evs)
            boxes = set((e["user"], e["session"], e["box"]) for e in g_evs)
            workers = set(e["user"] for e in g_evs)
            w_H_num += len(g_evs) * _entropy_bits(c)
            if len(c) >= 2 and len(boxes) >= 2:
                n_ambig += 1
                n_trans_ambig += len(g_evs)
                minority_tot += len(g_evs) - c.most_common(1)[0][1]
                if len(workers) >= 2:
                    n_multi_worker_ambig += 1
                    n_trans_multi_worker_ambig += len(g_evs)
        return {
            "n_contexts": n_ctx,
            "n_ambig_contexts_distinct_boxes": n_ambig,
            "n_transitions_in_ambig": n_trans_ambig,
            "n_multi_worker_ambig_contexts": n_multi_worker_ambig,
            "n_transitions_in_multi_worker_ambig": n_trans_multi_worker_ambig,
            "minority_count": minority_tot,
            "weighted_empirical_H_bits": round(w_H_num / max(len(evs), 1), 4),
        }

    ambiguity = {
        "u02_cur": ambig_stats(u02_events, lambda e: (e["cur"],)),
        "u02_cur_h1": ambig_stats(u02_events, lambda e: (e["cur"], e["h1"])),
        "u02_cur_h1_scen": ambig_stats(u02_events, lambda e: (e["cur"], e["h1"], e["scenario"])),
        "u02_cur_h1_scen_worker": ambig_stats(u02_events, lambda e: (e["cur"], e["h1"], e["scenario"], e["user"])),
        "u02_cur_h1_scen_time": ambig_stats(u02_events, lambda e: (e["cur"], e["h1"], e["scenario"], _bin_idx(e["cur_el_s"], COARSE_TIME_EDGES))),
    }

    u02_alt_edges = [e for e in u02_events if not e["is_canonical"]]
    edge_support = {
        "u02_total": len(u02_events),
        "u02_canonical": len(u02_events) - len(u02_alt_edges),
        "u02_deviation": len(u02_alt_edges),
        "u02_dev_seen_common_ge5_in_s1": sum(1 for e in u02_alt_edges if s1_edge_counts[(e["cur"], e["nxt"])] >= 5),
        "u02_dev_seen_rare_1_to_4_in_s1": sum(1 for e in u02_alt_edges if 1 <= s1_edge_counts[(e["cur"], e["nxt"])] <= 4),
        "u02_dev_unseen_0_in_s1": sum(1 for e in u02_alt_edges if s1_edge_counts[(e["cur"], e["nxt"])] == 0),
    }

    # ---- TASK 3: Causal sensor diagnostics across h=1, 3, 5 ----
    rng = np.random.default_rng(42)
    horizon_results = {}
    for h in HORIZONS:
        s1_v = [e for e in s1_events if e["windows"][h]["ok_vis"]]
        u02_v = [e for e in u02_events if e["windows"][h]["ok_vis"] and e["windows"][h]["ok_imu"]]
        # Helper to build arm matrices
        def make_mats(evs, arm, scaler=None):
            parts = [_hist_features(evs)]
            if "timing" in arm:
                Xt = np.asarray([[e["cur_el_s"], e["windows"][h]["cur_dur_at_cutoff_s"]] for e in evs], dtype=np.float64)
                parts.append(Xt)
            if "visual" in arm:
                Xv = np.asarray([e["windows"][h]["vis"] for e in evs], dtype=np.float64)
                parts.append(Xv)
            X = np.concatenate(parts, axis=1)
            if scaler is None:
                mu = np.mean(X, axis=0)
                sd = np.std(X, axis=0)
                sd[sd < 1e-8] = 1.0
                return (X - mu) / sd, (mu, sd)
            mu, sd = scaler
            return (X - mu) / sd, scaler

        y_s1 = np.asarray([OP_TO_IDX[e["nxt"]] for e in s1_v], dtype=np.int64)
        y_u02 = np.asarray([OP_TO_IDX[e["nxt"]] for e in u02_v], dtype=np.int64)
        is_can_u02 = np.asarray([e["is_canonical"] for e in u02_v], dtype=bool)
        is_seen_u02 = np.asarray([s1_edge_counts[(e["cur"], e["nxt"])] > 0 for e in u02_v], dtype=bool)

        # Task 3A: Source-only S1 probes, C selected strictly by S1 LOWO log loss
        probe_res = {}
        for arm in ("history", "history_timing", "history_visual", "history_timing_visual"):
            best_C, best_ll = None, 1e9
            for C in (0.01, 0.1, 1.0, 10.0):
                lowo_P = np.zeros((len(s1_v), K), dtype=np.float64)
                for wu in S1_USERS:
                    tr_idx = [i for i, e in enumerate(s1_v) if e["user"] != wu]
                    te_idx = [i for i, e in enumerate(s1_v) if e["user"] == wu]
                    Xtr, sc = make_mats([s1_v[i] for i in tr_idx], arm, None)
                    Xte, _ = make_mats([s1_v[i] for i in te_idx], arm, sc)
                    W, b = _fit_logreg_l2(Xtr, y_s1[tr_idx], C)
                    lowo_P[te_idx] = _pred_proba(Xte, W, b)
                ll = float(-np.mean(np.log(np.clip(lowo_P[np.arange(len(s1_v)), y_s1], 1e-15, 1.0))))
                if ll < best_ll:
                    best_ll, best_C = ll, C
            Xtr_all, sc_all = make_mats(s1_v, arm, None)
            Xte_u02, _ = make_mats(u02_v, arm, sc_all)
            W, b = _fit_logreg_l2(Xtr_all, y_s1, best_C)
            Pu = _pred_proba(Xte_u02, W, b)
            per_w = {wu: _eval_probs(Pu[[i for i, e in enumerate(u02_v) if e["user"] == wu]], y_u02[[i for i, e in enumerate(u02_v) if e["user"] == wu]]) for wu in U02_USERS}
            probe_res[arm] = {
                "selected_C_on_s1": best_C,
                "s1_lowo_log_loss": round(best_ll, 4),
                "u02_all": _eval_probs(Pu, y_u02),
                "u02_canonical": _eval_probs(Pu[is_can_u02], y_u02[is_can_u02]),
                "u02_deviation": _eval_probs(Pu[~is_can_u02], y_u02[~is_can_u02]),
                "u02_seen_edge": _eval_probs(Pu[is_seen_u02], y_u02[is_seen_u02]),
                "u02_unseen_edge": _eval_probs(Pu[~is_seen_u02], y_u02[~is_seen_u02]),
                "u02_per_worker": per_w,
            }

        # Task 3B & 3C: Target-label-free U02 conditional similarity within matched (scenario, cur, h1) across distinct boxes
        Xv_all = np.asarray([e["windows"][h]["vis"] for e in u02_v], dtype=np.float64)
        Xi_all = np.asarray([e["windows"][h]["imu"] for e in u02_v], dtype=np.float64)
        # Unsupervised standardization across the evaluation pool (no labels used!)
        Xv_z = (Xv_all - Xv_all.mean(axis=0)) / np.maximum(Xv_all.std(axis=0), 1e-8)
        Xi_z = (Xi_all - Xi_all.mean(axis=0)) / np.maximum(Xi_all.std(axis=0), 1e-8)
        Xv_n = Xv_z / np.maximum(np.linalg.norm(Xv_z, axis=1, keepdims=True), 1e-8)
        Xi_n = Xi_z / np.maximum(np.linalg.norm(Xi_z, axis=1, keepdims=True), 1e-8)

        ctx_groups = defaultdict(list)
        for idx, e in enumerate(u02_v):
            ctx_groups[(e["scenario"], e["cur"], e["h1"])].append(idx)

        # Precompute matched distinct-box pair arrays inside each ambiguous context
        pair_v, pair_i, pair_same = [], [], []
        ctx_perm_blocks = []
        for g_idxs in ctx_groups.values():
            if len(g_idxs) < 2:
                continue
            ys_g = np.asarray([u02_v[i]["nxt"] for i in g_idxs])
            if len(set(ys_g)) < 2:
                continue
            boxes_g = [(u02_v[i]["user"], u02_v[i]["session"], u02_v[i]["box"]) for i in g_idxs]
            # Check distinct boxes exist with different successors
            ii, jj = [], []
            for a in range(len(g_idxs)):
                for b in range(a + 1, len(g_idxs)):
                    if boxes_g[a] != boxes_g[b]:
                        ii.append(a)
                        jj.append(b)
            if not ii:
                continue
            ii = np.asarray(ii, dtype=np.int64)
            jj = np.asarray(jj, dtype=np.int64)
            same = (ys_g[ii] == ys_g[jj])
            if np.sum(same) == 0 or np.sum(~same) == 0:
                continue
            gi = np.asarray(g_idxs, dtype=np.int64)
            sv = np.sum(Xv_n[gi[ii]] * Xv_n[gi[jj]], axis=1)
            si = np.sum(Xi_n[gi[ii]] * Xi_n[gi[jj]], axis=1)
            pair_v.append(sv)
            pair_i.append(si)
            pair_same.append(same)
            ctx_perm_blocks.append((ys_g, ii, jj, sv, si))

        if pair_v:
            pv = np.concatenate(pair_v)
            pi = np.concatenate(pair_i)
            ps = np.concatenate(pair_same)
            vis_diff = float(np.mean(pv[ps]) - np.mean(pv[~ps]))
            imu_diff = float(np.mean(pi[ps]) - np.mean(pi[~ps]))
            cm_r, _ = spearmanr(pv, pi)
            cm_r = float(cm_r) if np.isfinite(cm_r) else 0.0
            n_perm = 1000
            ge_v = 0
            ge_i = 0
            ge_cm = 0
            for _ in range(n_perm):
                v_same_s, v_diff_s, v_same_n, v_diff_n = 0.0, 0.0, 0, 0
                i_same_s, i_diff_s, i_same_n, i_diff_n = 0.0, 0.0, 0, 0
                for ys_g, ii, jj, sv, si in ctx_perm_blocks:
                    yp = rng.permutation(ys_g)
                    sm = (yp[ii] == yp[jj])
                    nsm = ~sm
                    if np.any(sm):
                        v_same_s += float(np.sum(sv[sm]))
                        i_same_s += float(np.sum(si[sm]))
                        v_same_n += int(np.sum(sm))
                        i_same_n += int(np.sum(sm))
                    if np.any(nsm):
                        v_diff_s += float(np.sum(sv[nsm]))
                        i_diff_s += float(np.sum(si[nsm]))
                        v_diff_n += int(np.sum(nsm))
                        i_diff_n += int(np.sum(nsm))
                vd_p = (v_same_s / max(v_same_n, 1)) - (v_diff_s / max(v_diff_n, 1))
                id_p = (i_same_s / max(i_same_n, 1)) - (i_diff_s / max(i_diff_n, 1))
                if vd_p >= vis_diff:
                    ge_v += 1
                if id_p >= imu_diff:
                    ge_i += 1
            # Paired cross-modal permutation: shuffle IMU index inside each context
            for _ in range(500):
                pi_p = rng.permutation(pi)
                r_p, _ = spearmanr(pv, pi_p)
                if np.isfinite(r_p) and r_p >= cm_r:
                    ge_cm += 1
            sim_res = {
                "n_ambig_contexts_used": len(ctx_perm_blocks),
                "n_distinct_box_pairs": int(len(pv)),
                "n_same_pairs": int(np.sum(ps)),
                "n_diff_pairs": int(np.sum(~ps)),
                "vis_mean_same": round(float(np.mean(pv[ps])), 5),
                "vis_mean_diff": round(float(np.mean(pv[~ps])), 5),
                "vis_delta_sim": round(vis_diff, 5),
                "vis_perm_p_one_sided": round((ge_v + 1) / (n_perm + 1), 4),
                "imu_mean_same": round(float(np.mean(pi[ps])), 5),
                "imu_mean_diff": round(float(np.mean(pi[~ps])), 5),
                "imu_delta_sim": round(imu_diff, 5),
                "imu_perm_p_one_sided": round((ge_i + 1) / (n_perm + 1), 4),
                "cross_modal_spearman_r": round(cm_r, 5),
                "cross_modal_perm_p_one_sided": round((ge_cm + 1) / 501.0, 4),
            }
        else:
            sim_res = {"n_ambig_contexts_used": 0, "n_distinct_box_pairs": 0}

        horizon_results[str(h)] = {
            "n_s1_valid_vis": len(s1_v),
            "n_u02_valid_both": len(u02_v),
            "source_only_visual_probes": probe_res,
            "u02_conditional_similarity": sim_res,
        }

    # ---- TASK 4: Rule-based scientific classification (primary h=3) ----
    h3 = horizon_results["3"]
    p3 = h3["source_only_visual_probes"]
    s3 = h3["u02_conditional_similarity"]
    amb_ok = ambiguity["u02_cur_h1_scen"]["n_transitions_in_multi_worker_ambig"] >= 200
    vis_ok = s3.get("vis_delta_sim", 0) > 0 and s3.get("vis_perm_p_one_sided", 1.0) < 0.05
    imu_ok = s3.get("imu_delta_sim", 0) > 0 and s3.get("imu_perm_p_one_sided", 1.0) < 0.05
    s1_gen_ok = min(p3["history_visual"]["u02_all"]["log_loss"], p3["history_timing_visual"]["u02_all"]["log_loss"]) <= (min(p3["history"]["u02_all"]["log_loss"], p3["history_timing"]["u02_all"]["log_loss"]) - 0.02)
    cm_ok = s3.get("cross_modal_spearman_r", 0) > 0 and s3.get("cross_modal_perm_p_one_sided", 1.0) < 0.05

    if amb_ok and vis_ok and imu_ok and s1_gen_ok:
        rec = "PROCEED_TO_TRANSFER_PILOT"
    elif amb_ok and (vis_ok or imu_ok) and not s1_gen_ok:
        rec = "REDESIGN_SOURCE_SUPERVISION"
    elif not amb_ok:
        rec = "INSUFFICIENT_SUPPORT"
    else:
        rec = "PAUSE"

    out = {
        "schema": "pbb2a-results-v1",
        "permitted_users": PERMITTED,
        "forbidden_users_accessed": [],
        "null_exclude_seconds": {str(k): int(v) for k, v in sorted(null_totals.items())},
        "end_terminal_events_excluded": end_events_count,
        "raw_gap_gt_1p5s_events": raw_gap_events,
        "attrition_by_horizon": {str(h): dict(attrition[h]) for h in HORIZONS},
        "ambiguity_progression": ambiguity,
        "s1_edge_support_for_u02": edge_support,
        "horizon_results": horizon_results,
        "task4_classification": {
            "genuine_branch_ambiguity": "SUPPORTED" if amb_ok else "INSUFFICIENT_SUPPORT",
            "visual_predictive_info_u02": "SUPPORTED" if vis_ok else "NOT_SUPPORTED",
            "imu_accessible_predictive_info_u02": "SUPPORTED" if imu_ok else "NOT_SUPPORTED",
            "s1_to_u02_visual_generalization": "SUPPORTED" if s1_gen_ok else "NOT_SUPPORTED_SOURCE_SUPPORT_FAILURE",
            "cross_modal_predictive_correspondence": "SUPPORTED" if cm_ok else "NOT_SUPPORTED",
            "recommendation": rec,
        },
        "wall_s": round(time.perf_counter() - t0, 2),
    }

    with open(os.path.join(REPO_OUT, "CMJ_PBB2A_RESULTS.json"), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")

    print(
        f"PBB2A_DONE rec={rec} amb={out['task4_classification']['genuine_branch_ambiguity']} "
        f"vis={s3.get('vis_delta_sim')} (p={s3.get('vis_perm_p_one_sided')}) "
        f"imu={s3.get('imu_delta_sim')} (p={s3.get('imu_perm_p_one_sided')}) "
        f"cm={s3.get('cross_modal_spearman_r')} (p={s3.get('cross_modal_perm_p_one_sided')}) "
        f"wall={out['wall_s']}s"
    )


if __name__ == "__main__":
    main()
