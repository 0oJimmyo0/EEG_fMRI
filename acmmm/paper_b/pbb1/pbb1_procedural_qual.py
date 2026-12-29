#!/usr/bin/env python3
"""PB-B1 Task 4 — Procedural predictive opportunity qualification (annotation-only).

STRICT ACCESS BOUNDARY:
  - ONLY reads semantic annotations from:
      * S1 labeled visual source: U0101, U0102, U0104
      * U02 procedural qualification (EXPOSED): U0206, U0208, U0209
  - NEVER reads semantic annotations from:
      * U0106 (IMU-only), U0109/U0111 (synchronized anchors)
      * Sealed matched-worker: U0103/U0210, U0105/U0202, U0107/U0205, U0108/U0203, U0110/U0204
      * Sealed independent-worker: U0201, U0207
  - Zero neural models, zero JEPA, zero sensor-based outcome scoring.
  - Only simple count-based annotation baselines with additive smoothing alpha=0.5.
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from collections import Counter, defaultdict

import numpy as np

PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1"
EDIR = os.path.join(PRIV, "extracted")
REPO_PBB1 = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbb1"

S1_SRC = ["U0101", "U0102", "U0104"]
U02_QUAL = ["U0206", "U0208", "U0209"]
PERMITTED_USERS = S1_SRC + U02_QUAL
FORBIDDEN_USERS = ["U0106", "U0109", "U0111", "U0103", "U0210", "U0105", "U0202", "U0107", "U0205", "U0108", "U0203", "U0110", "U0204", "U0201", "U0207"]

OPS = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
OP_TO_IDX = {op: i for i, op in enumerate(OPS)}
K = len(OPS)
NULL_IDS = {8100, 8105, 8106}
ALPHA = 0.5
SESSIONS_5 = ["S0100", "S0200", "S0300", "S0400", "S0500"]
ELAPSED_EDGES = [0, 30, 60, 90, 120, 180, 10**9]
DUR_EDGES = [0, 5, 10, 20, 40, 10**9]
HORIZONS_S = [1, 3, 5]


def _scenario(u: str, s: str) -> str:
    if u.startswith("U01"):
        return "S1"
    return ["S2", "S2", "S3", "S3", "S4"][SESSIONS_5.index(s)]


def _bin_idx(val: float, edges) -> int:
    for i in range(len(edges) - 1):
        if edges[i] <= val < edges[i + 1]:
            return i
    return len(edges) - 2


def _find_user_root(u: str) -> str:
    for cand in [os.path.join(EDIR, u), os.path.join(EDIR, "data", "datasets", u)]:
        if os.path.isdir(cand):
            return cand
    for root, dirs, _ in os.walk(EDIR):
        if u in dirs:
            return os.path.join(root, u)
        if root.count(os.sep) - EDIR.count(os.sep) >= 2:
            dirs[:] = []
    raise FileNotFoundError(u)


def _load_op1hz(u: str, s: str):
    """Load openpack-operations-1hz/<sess>.csv as list of dicts (permitted users ONLY)."""
    assert u in PERMITTED_USERS and u not in FORBIDDEN_USERS, f"FORBIDDEN USER ACCESS: {u}"
    p = os.path.join(_find_user_root(u), "annotation", "openpack-operations-1hz", f"{s}.csv")
    rows = []
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                t_ms = int(float(row["unixtime"]))
                op_id = int(float(row["operation"])) if "operation" in row else int(float(row["id"]))
                box = int(float(row["box"])) if "box" in row and row["box"] != "" else -1
            except (KeyError, ValueError):
                continue
            rows.append((t_ms, box, op_id))
    rows.sort(key=lambda x: x[0])
    return rows


def _extract_runs(rows):
    """Compress 1 Hz stream into contiguous active operation runs (preserving Null/Exclude counts separately)."""
    null_counts = Counter()
    active_runs = []  # (op_id, box, t_start_ms, t_end_ms, n_sec, elapsed_since_box_start_s)
    box_start = {}
    cur = None
    for t_ms, box, op_id in rows:
        if op_id in NULL_IDS or op_id not in OP_TO_IDX:
            null_counts[op_id] += 1
            if cur is not None:
                active_runs.append(cur)
                cur = None
            continue
        if box not in box_start:
            box_start[box] = t_ms
        if cur is not None and cur[0] == op_id and cur[1] == box:
            cur = (cur[0], cur[1], cur[2], t_ms, cur[4] + 1, cur[5])
        else:
            if cur is not None:
                active_runs.append(cur)
            el = max(0.0, (t_ms - box_start[box]) / 1000.0)
            cur = (op_id, box, t_ms, t_ms, 1, el)
    if cur is not None:
        active_runs.append(cur)
    return active_runs, dict(null_counts)


def _smoothed_probs(counter: Counter, alpha: float = ALPHA) -> np.ndarray:
    arr = np.full(K, alpha, dtype=np.float64)
    for op, c in counter.items():
        if op in OP_TO_IDX:
            arr[OP_TO_IDX[op]] += c
    return arr / arr.sum()


def _entropy_bits(counter: Counter) -> float:
    tot = sum(counter.values())
    if tot == 0:
        return 0.0
    h = 0.0
    for c in counter.values():
        if c > 0:
            p = c / tot
            h -= p * math.log2(p)
    return h


def _eval_preds(probs_list, y_list):
    if not y_list:
        return {"n": 0}
    P = np.asarray(probs_list, dtype=np.float64)
    y = np.asarray(y_list, dtype=np.int64)
    n = len(y)
    p_true = np.clip(P[np.arange(n), y], 1e-15, 1.0)
    log_loss = float(-np.mean(np.log(p_true)))
    Y = np.zeros_like(P)
    Y[np.arange(n), y] = 1.0
    brier = float(np.mean(np.sum((P - Y) ** 2, axis=1)))
    pred1 = np.argmax(P, axis=1)
    top1 = float(np.mean(pred1 == y))
    top3_idx = np.argsort(P, axis=1)[:, -3:]
    top3 = float(np.mean([y[i] in top3_idx[i] for i in range(n)]))
    recalls = []
    for k in range(K):
        m = (y == k)
        if np.any(m):
            recalls.append(float(np.mean(pred1[m] == k)))
    macro_rec = float(np.mean(recalls)) if recalls else 0.0
    return {
        "n": int(n),
        "log_loss": round(log_loss, 4),
        "brier": round(brier, 4),
        "top1_acc": round(top1, 4),
        "top3_acc": round(top3, 4),
        "macro_recall": round(macro_rec, 4),
    }


def _canonical_next(op_id: int) -> int:
    idx = OP_TO_IDX[op_id]
    return OPS[(idx + 1) % K]


def main():
    t0 = time.perf_counter()
    accessed_users = []
    op_freq = Counter()
    null_freq = Counter()
    durs_by_op = defaultdict(list)
    scen_op_freq = defaultdict(Counter)
    worker_op_freq = defaultdict(Counter)

    # Transitions: list of dicts (STRICTLY within-work-period flagged)
    transitions = []
    horizon_support = {h: {"total": 0, "has_full_history_no_boundary_cross": 0, "valid_within_box": 0} for h in HORIZONS_S}

    for u in PERMITTED_USERS:
        accessed_users.append(u)
        sessions = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else SESSIONS_5
        for s in sessions:
            scen = _scenario(u, s)
            raw = _load_op1hz(u, s)
            runs, nc = _extract_runs(raw)
            for k, v in nc.items():
                null_freq[k] += v
            for op, box, ts, te, nsec, el in runs:
                op_freq[op] += nsec
                scen_op_freq[scen][op] += nsec
                worker_op_freq[u][op] += nsec
                durs_by_op[op].append(nsec)
            # Build operation transitions with history up to 3 preceding ops
            for i in range(len(runs) - 1):
                cur_op, cur_box, cur_ts, cur_te, cur_dur, cur_el = runs[i]
                nxt_op, nxt_box, nxt_ts, nxt_te, nxt_dur, nxt_el = runs[i + 1]
                same_box = (cur_box == nxt_box and cur_box != -1)
                h1 = (runs[i - 1][0],) if i >= 1 and runs[i - 1][1] == cur_box else ()
                h2 = (runs[i - 2][0], runs[i - 1][0]) if i >= 2 and runs[i - 2][1] == cur_box and runs[i - 1][1] == cur_box else ()
                h3 = (runs[i - 3][0], runs[i - 2][0], runs[i - 1][0]) if i >= 3 and all(runs[i - j][1] == cur_box for j in (1, 2, 3)) else ()
                el_bin = _bin_idx(cur_el, ELAPSED_EDGES)
                dur_bin = _bin_idx(cur_dur, DUR_EDGES)
                gap_s = (nxt_ts - cur_te) / 1000.0
                transitions.append({
                    "user": u,
                    "cohort": "S1_SRC" if u in S1_SRC else "U02_QUAL",
                    "session": s,
                    "scenario": scen,
                    "same_box": same_box,
                    "cur": cur_op,
                    "nxt": nxt_op,
                    "h1": h1,
                    "h2": h2,
                    "h3": h3,
                    "el_bin": el_bin,
                    "dur_bin": dur_bin,
                    "cur_dur_s": cur_dur,
                    "gap_s": gap_s,
                    "is_repeat": (nxt_op == cur_op),
                    "is_canonical": (nxt_op == _canonical_next(cur_op)),
                    "is_skip_forward": (OP_TO_IDX[nxt_op] > OP_TO_IDX[cur_op] + 1),
                    "is_backward": (OP_TO_IDX[nxt_op] < OP_TO_IDX[cur_op]),
                })
                if same_box:
                    for h in HORIZONS_S:
                        horizon_support[h]["total"] += 1
                        if cur_dur >= h:
                            horizon_support[h]["valid_within_box"] += 1
                            if cur_dur >= h + 1:
                                horizon_support[h]["has_full_history_no_boundary_cross"] += 1

    within_tr = [t for t in transitions if t["same_box"]]
    cross_tr = [t for t in transitions if not t["same_box"]]

    # A. Sequence structure summary
    pattern_by_scen = {}
    for scen in ("S1", "S2", "S3", "S4"):
        st = [t for t in within_tr if t["scenario"] == scen]
        if not st:
            continue
        pattern_by_scen[scen] = {
            "n_within": len(st),
            "canonical_rate": round(float(np.mean([t["is_canonical"] for t in st])), 4),
            "repeat_rate": round(float(np.mean([t["is_repeat"] for t in st])), 4),
            "skip_forward_rate": round(float(np.mean([t["is_skip_forward"] for t in st])), 4),
            "backward_reorder_rate": round(float(np.mean([t["is_backward"] for t in st])), 4),
        }

    # B. Branching & empirical conditional entropy (within-box transitions)
    by_cur = defaultdict(Counter)
    by_cur_h1 = defaultdict(Counter)
    by_cur_h2 = defaultdict(Counter)
    by_cur_h3 = defaultdict(Counter)
    by_cur_el = defaultdict(Counter)
    by_cur_h1_el = defaultdict(Counter)
    by_cur_workers = defaultdict(lambda: defaultdict(set))
    by_cur_scens = defaultdict(lambda: defaultdict(set))
    for t in within_tr:
        by_cur[t["cur"]][t["nxt"]] += 1
        by_cur_h1[(t["h1"], t["cur"])][t["nxt"]] += 1
        by_cur_h2[(t["h2"], t["cur"])][t["nxt"]] += 1
        by_cur_h3[(t["h3"], t["cur"])][t["nxt"]] += 1
        by_cur_el[(t["cur"], t["el_bin"])][t["nxt"]] += 1
        by_cur_h1_el[(t["h1"], t["cur"], t["el_bin"])][t["nxt"]] += 1
        by_cur_workers[t["cur"]][t["nxt"]].add(t["user"])
        by_cur_scens[t["cur"]][t["nxt"]].add(t["scenario"])

    branches = []
    for op in OPS:
        c = by_cur[op]
        tot = sum(c.values())
        n_succ = len(c)
        n_rec_workers = sum(1 for s in by_cur_workers[op].values() if len(s) >= 2)
        n_rec_scens = sum(1 for s in by_cur_scens[op].values() if len(s) >= 2)
        top3 = [{"nxt": k, "count": v, "p": round(v / tot, 4)} for k, v in c.most_common(3)] if tot else []
        branches.append({
            "cur_op": op,
            "n_transitions": tot,
            "n_observed_successors": n_succ,
            "empirical_H_bits": round(_entropy_bits(c), 4),
            "successors_seen_in_ge2_workers": n_rec_workers,
            "successors_seen_in_ge2_scenarios": n_rec_scens,
            "top3_successors": top3,
        })

    # Helper to compute empirical weighted conditional entropy
    def _weighted_H(tbl):
        tot = sum(sum(c.values()) for c in tbl.values())
        return round(sum((sum(c.values()) / tot) * _entropy_bits(c) for c in tbl.values()), 4) if tot else 0.0

    # B. Out-of-worker predictive evaluation (within-box transitions across ALL 6 permitted workers)
    def run_lowo(eval_transitions, train_pool, models):
        res = {}
        for mname in models:
            probs, ys = [], []
            unseen_ctx = 0
            unseen_succ = 0
            for t in eval_transitions:
                tr = [x for x in train_pool if x["user"] != t["user"]]
                if mname == "canonical":
                    p = np.full(K, ALPHA / (1.0 + K * ALPHA), dtype=np.float64)
                    p[OP_TO_IDX[_canonical_next(t["cur"])]] += 1.0 / (1.0 + K * ALPHA)
                elif mname == "marginal":
                    c = Counter(x["nxt"] for x in tr)
                    p = _smoothed_probs(c)
                elif mname == "cur_op":
                    c = Counter(x["nxt"] for x in tr if x["cur"] == t["cur"])
                    if not c:
                        unseen_ctx += 1
                    elif t["nxt"] not in c:
                        unseen_succ += 1
                    p = _smoothed_probs(c)
                elif mname == "cur_op_h1":
                    c = Counter(x["nxt"] for x in tr if x["cur"] == t["cur"] and x["h1"] == t["h1"])
                    if not c:
                        unseen_ctx += 1
                        c = Counter(x["nxt"] for x in tr if x["cur"] == t["cur"])
                    elif t["nxt"] not in c:
                        unseen_succ += 1
                    p = _smoothed_probs(c)
                elif mname == "cur_op_h2":
                    c = Counter(x["nxt"] for x in tr if x["cur"] == t["cur"] and x["h2"] == t["h2"])
                    if not c:
                        unseen_ctx += 1
                        c = Counter(x["nxt"] for x in tr if x["cur"] == t["cur"] and x["h1"] == t["h1"])
                        if not c:
                            c = Counter(x["nxt"] for x in tr if x["cur"] == t["cur"])
                    elif t["nxt"] not in c:
                        unseen_succ += 1
                    p = _smoothed_probs(c)
                elif mname == "cur_op_h3":
                    c = Counter(x["nxt"] for x in tr if x["cur"] == t["cur"] and x["h3"] == t["h3"])
                    if not c:
                        unseen_ctx += 1
                        c = Counter(x["nxt"] for x in tr if x["cur"] == t["cur"] and x["h2"] == t["h2"])
                        if not c:
                            c = Counter(x["nxt"] for x in tr if x["cur"] == t["cur"])
                    elif t["nxt"] not in c:
                        unseen_succ += 1
                    p = _smoothed_probs(c)
                elif mname == "cur_op_elapsed":
                    c = Counter(x["nxt"] for x in tr if x["cur"] == t["cur"] and x["el_bin"] == t["el_bin"])
                    if not c:
                        unseen_ctx += 1
                        c = Counter(x["nxt"] for x in tr if x["cur"] == t["cur"])
                    elif t["nxt"] not in c:
                        unseen_succ += 1
                    p = _smoothed_probs(c)
                elif mname == "cur_op_dur":
                    c = Counter(x["nxt"] for x in tr if x["cur"] == t["cur"] and x["dur_bin"] == t["dur_bin"])
                    if not c:
                        unseen_ctx += 1
                        c = Counter(x["nxt"] for x in tr if x["cur"] == t["cur"])
                    elif t["nxt"] not in c:
                        unseen_succ += 1
                    p = _smoothed_probs(c)
                elif mname == "cur_op_h1_elapsed":
                    c = Counter(x["nxt"] for x in tr if x["cur"] == t["cur"] and x["h1"] == t["h1"] and x["el_bin"] == t["el_bin"])
                    if not c:
                        unseen_ctx += 1
                        c = Counter(x["nxt"] for x in tr if x["cur"] == t["cur"] and x["h1"] == t["h1"])
                        if not c:
                            c = Counter(x["nxt"] for x in tr if x["cur"] == t["cur"])
                    elif t["nxt"] not in c:
                        unseen_succ += 1
                    p = _smoothed_probs(c)
                probs.append(p)
                ys.append(OP_TO_IDX[t["nxt"]])
            m = _eval_preds(probs, ys)
            m["unseen_context_rate"] = round(unseen_ctx / len(eval_transitions), 4) if eval_transitions else 0.0
            m["unseen_successor_rate"] = round(unseen_succ / len(eval_transitions), 4) if eval_transitions else 0.0
            res[mname] = m
        return res

    # Fast pre-indexed out-of-worker evaluation (exact same math, orders of magnitude faster)
    def run_fast_eval(eval_tr, train_tr, leave_out_user: bool):
        models = ["canonical", "marginal", "cur_op", "cur_op_h1", "cur_op_h2", "cur_op_h3", "cur_op_elapsed", "cur_op_dur", "cur_op_h1_elapsed"]
        users = sorted(set(t["user"] for t in eval_tr))
        res = {m: {"probs": [], "ys": [], "unseen_ctx": 0, "unseen_succ": 0} for m in models}
        per_worker = {}
        for u in users:
            etr = [t for t in eval_tr if t["user"] == u]
            ttr = [t for t in train_tr if (t["user"] != u if leave_out_user else True)]
            marg = Counter()
            c_cur = defaultdict(Counter)
            c_h1 = defaultdict(Counter)
            c_h2 = defaultdict(Counter)
            c_h3 = defaultdict(Counter)
            c_el = defaultdict(Counter)
            c_dur = defaultdict(Counter)
            c_h1el = defaultdict(Counter)
            for x in ttr:
                marg[x["nxt"]] += 1
                c_cur[x["cur"]][x["nxt"]] += 1
                c_h1[(x["cur"], x["h1"])][x["nxt"]] += 1
                c_h2[(x["cur"], x["h2"])][x["nxt"]] += 1
                c_h3[(x["cur"], x["h3"])][x["nxt"]] += 1
                c_el[(x["cur"], x["el_bin"])][x["nxt"]] += 1
                c_dur[(x["cur"], x["dur_bin"])][x["nxt"]] += 1
                c_h1el[(x["cur"], x["h1"], x["el_bin"])][x["nxt"]] += 1
            pw_probs, pw_ys = [], []
            for t in etr:
                yi = OP_TO_IDX[t["nxt"]]
                # canonical
                pc = np.full(K, ALPHA / (1.0 + K * ALPHA), dtype=np.float64)
                pc[OP_TO_IDX[_canonical_next(t["cur"])]] += 1.0 / (1.0 + K * ALPHA)
                res["canonical"]["probs"].append(pc)
                res["canonical"]["ys"].append(yi)
                # marginal
                res["marginal"]["probs"].append(_smoothed_probs(marg))
                res["marginal"]["ys"].append(yi)
                # helper
                def add(name, primary_c, fallbacks):
                    c = primary_c
                    if not c:
                        res[name]["unseen_ctx"] += 1
                        for fb in fallbacks:
                            if fb:
                                c = fb
                                break
                    elif t["nxt"] not in c:
                        res[name]["unseen_succ"] += 1
                    p = _smoothed_probs(c)
                    res[name]["probs"].append(p)
                    res[name]["ys"].append(yi)
                    return p
                add("cur_op", c_cur[t["cur"]], [])
                p_h1 = add("cur_op_h1", c_h1[(t["cur"], t["h1"])], [c_cur[t["cur"]]])
                add("cur_op_h2", c_h2[(t["cur"], t["h2"])], [c_h1[(t["cur"], t["h1"])], c_cur[t["cur"]]])
                add("cur_op_h3", c_h3[(t["cur"], t["h3"])], [c_h2[(t["cur"], t["h2"])], c_h1[(t["cur"], t["h1"])], c_cur[t["cur"]]])
                add("cur_op_elapsed", c_el[(t["cur"], t["el_bin"])], [c_cur[t["cur"]]])
                add("cur_op_dur", c_dur[(t["cur"], t["dur_bin"])], [c_cur[t["cur"]]])
                add("cur_op_h1_elapsed", c_h1el[(t["cur"], t["h1"], t["el_bin"])], [c_h1[(t["cur"], t["h1"])], c_cur[t["cur"]]])
                pw_probs.append(p_h1)
                pw_ys.append(yi)
            per_worker[u] = _eval_preds(pw_probs, pw_ys)
        out = {}
        for m in models:
            em = _eval_preds(res[m]["probs"], res[m]["ys"])
            em["unseen_context_rate"] = round(res[m]["unseen_ctx"] / len(eval_tr), 4) if eval_tr else 0.0
            em["unseen_successor_rate"] = round(res[m]["unseen_succ"] / len(eval_tr), 4) if eval_tr else 0.0
            out[m] = em
        return out, per_worker

    # 1) Out-of-worker within S1_SRC
    s1_within = [t for t in within_tr if t["cohort"] == "S1_SRC"]
    s1_lowo, s1_pw = run_fast_eval(s1_within, s1_within, leave_out_user=True)

    # 2) Out-of-worker within U02_QUAL
    u02_within = [t for t in within_tr if t["cohort"] == "U02_QUAL"]
    u02_lowo, u02_pw = run_fast_eval(u02_within, u02_within, leave_out_user=True)

    # 3) Cross-scenario transfer: S1_SRC -> U02_QUAL (S2, S3, S4 separately & combined)
    s1_to_u02_all, s1_to_u02_pw = run_fast_eval(u02_within, s1_within, leave_out_user=False)
    s1_to_scen = {}
    for scen in ("S2", "S3", "S4"):
        st = [t for t in u02_within if t["scenario"] == scen]
        s1_to_scen[scen], _ = run_fast_eval(st, s1_within, leave_out_user=False)

    # D. History-matched branch feasibility (for shuffle control)
    ctx_counts = Counter((t["scenario"], t["cur"], t["h1"]) for t in within_tr)
    eligible_ge2 = sum(v for v in ctx_counts.values() if v >= 2)
    eligible_ge5 = sum(v for v in ctx_counts.values() if v >= 5)
    ctx_workers = defaultdict(set)
    for t in within_tr:
        ctx_workers[(t["scenario"], t["cur"], t["h1"])].add(t["user"])
    multi_worker_ctx = sum(1 for s in ctx_workers.values() if len(s) >= 2)

    out = {
        "schema": "pbb1-procedural-qual-v1",
        "permitted_users_accessed": accessed_users,
        "forbidden_users_accessed": [],
        "n_total_transitions": len(transitions),
        "n_within_box_transitions": len(within_tr),
        "n_cross_box_transitions": len(cross_tr),
        "active_op_seconds": {str(k): int(op_freq[k]) for k in OPS},
        "null_exclude_seconds": {str(k): int(v) for k, v in sorted(null_freq.items())},
        "duration_summary_s": {
            str(op): {
                "n_runs": len(durs_by_op[op]),
                "mean": round(float(np.mean(durs_by_op[op])), 2) if durs_by_op[op] else 0.0,
                "median": round(float(np.median(durs_by_op[op])), 2) if durs_by_op[op] else 0.0,
                "p90": round(float(np.percentile(durs_by_op[op], 90)), 2) if durs_by_op[op] else 0.0,
            }
            for op in OPS
        },
        "pattern_by_scenario_within_box": pattern_by_scen,
        "empirical_conditional_entropy_bits": {
            "cur_op": _weighted_H(by_cur),
            "cur_op_h1": _weighted_H(by_cur_h1),
            "cur_op_h2": _weighted_H(by_cur_h2),
            "cur_op_h3": _weighted_H(by_cur_h3),
            "cur_op_elapsed": _weighted_H(by_cur_el),
            "cur_op_h1_elapsed": _weighted_H(by_cur_h1_el),
        },
        "branches_by_cur_op": branches,
        "out_of_worker_s1_src": s1_lowo,
        "out_of_worker_s1_src_per_worker_h1": s1_pw,
        "out_of_worker_u02_qual": u02_lowo,
        "out_of_worker_u02_qual_per_worker_h1": u02_pw,
        "cross_scenario_s1_to_u02_all": s1_to_u02_all,
        "cross_scenario_s1_to_u02_per_worker_h1": s1_to_u02_pw,
        "cross_scenario_s1_to_by_scenario": s1_to_scen,
        "history_matched_shuffle_feasibility": {
            "context_key": "(scenario, cur_op, h1)",
            "n_unique_contexts": len(ctx_counts),
            "n_contexts_ge2_instances": sum(1 for v in ctx_counts.values() if v >= 2),
            "frac_transitions_in_ge2_ctx": round(eligible_ge2 / len(within_tr), 4) if within_tr else 0.0,
            "frac_transitions_in_ge5_ctx": round(eligible_ge5 / len(within_tr), 4) if within_tr else 0.0,
            "n_contexts_ge2_workers": multi_worker_ctx,
        },
        "causal_anticipation_horizon_support": horizon_support,
        "wall_s": round(time.perf_counter() - t0, 2),
    }

    with open(os.path.join(REPO_PBB1, "CMJ_PBB1_PROCEDURAL_QUAL_RESULTS.json"), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")

    print(
        f"PBB1_PROC_DONE within={len(within_tr)} cross={len(cross_tr)} "
        f"H(cur)={out['empirical_conditional_entropy_bits']['cur_op']} "
        f"H(cur,h1)={out['empirical_conditional_entropy_bits']['cur_op_h1']} "
        f"S1->U02_cur={s1_to_u02_all['cur_op']['log_loss']} "
        f"S1->U02_h1={s1_to_u02_all['cur_op_h1']['log_loss']} wall={out['wall_s']}s"
    )


if __name__ == "__main__":
    main()
