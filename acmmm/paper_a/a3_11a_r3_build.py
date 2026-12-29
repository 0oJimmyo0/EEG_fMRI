"""A3-11A-R3 GRID construction closeout builder.

Constructs 3 nested k20 subset k200 assignments using natural random-rate block packing
(NO distinct-letter forcing) with exact speaker and command/color incidence balance via MILP.
Builds and certifies ALL 3 assignments x 8 schedules = 24 schedules:
  - {k20, k200} x {up, down} x {alpha=0.01, alpha=0.10}
  - 200 updates/epoch x (160 bg + 16 dist) = 32,000 + 3,200 = 35,200 presentations/epoch
  - Fixed background: 20 groups x 10 blocks = 200 distinct blocks, cycled 10x/epoch
  - Exact per-update speaker parity (k20=10x/blk, k200=1x/blk)
  - Full 16 Boolean risks, singleton version space {0011}/{0101}
  - Per-recording weighted additive convexity certificates (max |grad| at s=0 == 0.0)
  - Full nuisance audit separating chance deviation from label association
  - Matched recording inventory, unique pairing coverage, exposure & repetition concentration
"""
from __future__ import annotations

import collections
import csv
import hashlib
import itertools
import json
import math
import os
import re
import time
import zipfile

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_11A = os.path.join(DATA, "paper_a-a3_11a")
PRIV_11AR3 = os.path.join(DATA, "paper_a-a3_11a_r3")
ZIP_PATH = os.path.join(PRIV_11A, "raw_meta", "alignments.zip")
HIST_MAN = os.path.join(PRIV_11A, "grid_feasibility_manifest_v1.json")
SPEC_PATH = os.path.join(P, "A3_11A_R3_FROZEN_SPEC.json")

COMMANDS = ["bin", "lay", "place", "set"]
COLORS = ["blue", "green", "red", "white"]
STATE_ORDER = ["00", "01", "10", "11"]
ATTR_CHANCE = {"prep": 0.25, "let": 0.04, "dig": 0.10, "adv": 0.25}
TIMING_KEYS = ["cmd_col_dur_s", "cmd_start_s", "col_start_s", "cmd_col_end_s", "prep_onset_s", "gap_col_to_prep_s"]
THRESHOLD = 0.03
N_ASSIGN = 3


def sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_raw() -> dict:
    pat = re.compile(r"^alignments/(s\d+)/([a-z0-9]+)\.align$")
    out = {}
    with zipfile.ZipFile(ZIP_PATH) as z:
        for n in sorted(z.namelist()):
            m = pat.match(n)
            if not m:
                continue
            lines = z.read(n).decode("utf-8", "replace").strip().splitlines()
            words, spans = [], []
            file_end = None
            for ln in lines:
                a, b, w = ln.strip().split()
                file_end = int(b)
                if w.lower() not in ("sil", "sp"):
                    words.append(w.lower())
                    spans.append((int(a), int(b)))
            out[(m.group(1), m.group(2))] = {
                "spk": m.group(1),
                "code": m.group(2),
                "cmd": words[0],
                "col": words[1],
                "prep": words[2],
                "let": words[3],
                "dig": words[4],
                "adv": words[5],
                "cmd_start_s": spans[0][0] / 25000.0,
                "col_start_s": spans[1][0] / 25000.0,
                "cmd_col_end_s": spans[1][1] / 25000.0,
                "prep_onset_s": spans[2][0] / 25000.0,
                "cmd_col_dur_s": (spans[1][1] - spans[0][0]) / 25000.0,
                "gap_col_to_prep_s": (spans[2][0] - spans[1][1]) / 25000.0,
                "end_sample": file_end,
            }
    return out


def make_supports(blk: dict, raw: dict) -> tuple[list[dict], list[dict]]:
    c0, c1 = blk["cmd_pair"]
    k0, k1 = blk["col_pair"]
    C = [[raw[(blk["spk"], r["code"])] for r in blk["cells"][f"{c}_{k}"]] for c in (c0, c1) for k in (k0, k1)]

    def row(a, v, st):
        yc, yk = int(a["cmd"] != v["cmd"]), int(a["col"] != v["col"])
        assert f"{yc}{yk}" == st and a["code"] != v["code"]
        return {"audio": a, "video": v, "state": st, "yC": yc, "yK": yk}

    q0, q1 = [], []
    for ci in range(4):
        q0.append(row(C[ci][0], C[ci][1], "00"))
        q0.append(row(C[ci][1], C[ci][0], "00"))
    for (i, j) in [(0, 3), (1, 2)]:
        for ri in (0, 1):
            q0.append(row(C[i][ri], C[j][ri], "11"))
            q0.append(row(C[j][ri], C[i][ri], "11"))
    for (i, j) in [(0, 1), (2, 3)]:
        for ri in (0, 1):
            q1.append(row(C[i][ri], C[j][ri], "01"))
            q1.append(row(C[j][ri], C[i][ri], "01"))
    for (i, j) in [(0, 2), (1, 3)]:
        for ri in (0, 1):
            q1.append(row(C[i][ri], C[j][ri], "10"))
            q1.append(row(C[j][ri], C[i][ri], "10"))
    return q0, q1


def pack_random_natural_blocks(recs: list[dict], rng: np.random.Generator) -> list[dict]:
    """Natural random-rate recording-disjoint 2x2x2 block packing (NO distinct-letter forcing)."""
    pools = collections.defaultdict(list)
    for r in recs:
        pools[(r["cmd"], r["col"])].append(r)
    for k in pools:
        perm = rng.permutation(len(pools[k])).tolist()
        pools[k] = [pools[k][i] for i in perm]

    all_types = [(cp, kp) for cp in itertools.combinations(COMMANDS, 2) for kp in itertools.combinations(COLORS, 2)]
    ptr = {k: 0 for k in pools}
    rem = lambda k: len(pools[k]) - ptr[k]
    blocks = []

    while True:
        best = None
        best_score = -1
        for idx in rng.permutation(len(all_types)).tolist():
            (c0, c1), (k0, k1) = all_types[idx]
            cells = [(c0, k0), (c0, k1), (c1, k0), (c1, k1)]
            mins = min(rem(cell) for cell in cells)
            if mins >= 2 and mins > best_score:
                best_score = mins
                best = ((c0, c1), (k0, k1), cells)
        if best is None:
            break
        (c0, c1), (k0, k1), cells = best
        cell_recs = {}
        for cell in cells:
            chosen = pools[cell][ptr[cell]:ptr[cell] + 2]
            ptr[cell] += 2
            cell_recs[f"{cell[0]}_{cell[1]}"] = [{"code": r["code"]} for r in chosen]
        blocks.append({"spk": recs[0]["spk"], "cmd_pair": [c0, c1], "col_pair": [k0, k1], "cells": cell_recs})
    return blocks


def eval_cat_dev_4state(blks: list[dict], raw: dict) -> tuple[float, dict]:
    """Compute max |match_rate - chance| across all 4 states x 4 attributes."""
    rows = [r for b in blks for q in make_supports(b, raw) for r in q]
    max_dev = 0.0
    detail = {}
    for attr, ch in ATTR_CHANCE.items():
        by_st = {}
        for st in STATE_ORDER:
            sub = [r for r in rows if r["state"] == st]
            mr = float(np.mean([r["audio"][attr] == r["video"][attr] for r in sub]))
            by_st[st] = {"match_rate": mr, "abs_dev": abs(mr - ch)}
        detail[attr] = {"chance": ch, "max_abs_dev": max(v["abs_dev"] for v in by_st.values()), "by_state": by_st}
        max_dev = max(max_dev, detail[attr]["max_abs_dev"])
    return max_dev, detail


def select_bal(pool: list[dict], per_spk: int, total_cmd: int, total_col: int, forced=None, seed: int = 42) -> list[int]:
    n = len(pool)
    spks = sorted({b["spk"] for b in pool}, key=lambda s: int(s[1:]))
    A = np.zeros((len(spks) + 8, n))
    si = {s: i for i, s in enumerate(spks)}
    ci = {c: i for i, c in enumerate(COMMANDS)}
    ki = {k: i for i, k in enumerate(COLORS)}
    for j, b in enumerate(pool):
        A[si[b["spk"]], j] = 1.0
        for c in b["cmd_pair"]:
            A[len(spks) + ci[c], j] += 1.0
        for k in b["col_pair"]:
            A[len(spks) + 4 + ki[k], j] += 1.0
    rhs = np.array([float(per_spk)] * len(spks) + [float(total_cmd)] * 4 + [float(total_col)] * 4)
    lb, ub = np.zeros(n), np.ones(n)
    if forced:
        for j, b in enumerate(pool):
            if (b["spk"], b["_idx"]) in forced:
                lb[j] = 1.0
    res = milp(
        c=np.random.default_rng(seed).random(n),
        integrality=np.ones(n),
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, rhs, rhs),
        options={"time_limit": 60},
    )
    assert res.status == 0 and res.x is not None, f"MILP failed: status={res.status}"
    return [j for j, x in enumerate(res.x) if x > 0.5]


def build_fixed_bg_schedule(k20: list[dict], k200: list[dict], seed: int) -> dict:
    """Build 200-update schedule with exact per-update speaker parity and 20x10 fixed background groups."""
    rng = np.random.default_rng(seed)
    spks = sorted({b["spk"] for b in k20}, key=lambda s: int(s[1:]))
    by_spk_20 = {s: [i for i, b in enumerate(k20) if b["spk"] == s] for s in spks}
    by_spk_200 = {s: [i for i, b in enumerate(k200) if b["spk"] == s] for s in spks}
    assert all(len(by_spk_20[s]) == 1 for s in spks)
    assert all(len(by_spk_200[s]) == 10 for s in spks)

    # Shuffle each speaker's 10 blocks in k200
    spk_queues = {}
    for s in spks:
        arr = list(by_spk_200[s])
        rng.shuffle(arr)
        spk_queues[s] = arr

    # Interleave 10 rounds of 20 speakers (permuted each round)
    upd_k20 = []
    upd_k200 = []
    for r in range(10):
        order = list(spks)
        rng.shuffle(order)
        for s in order:
            upd_k20.append(by_spk_20[s][0])
            upd_k200.append(spk_queues[s][r])

    # Partition k200 (200 blocks) into 20 fixed background groups of 10 distinct blocks
    bg_perm = list(range(200))
    rng.shuffle(bg_perm)
    bg_groups = [bg_perm[g * 10:(g + 1) * 10] for g in range(20)]
    upd_bg_group = [t % 20 for t in range(200)]

    assert len(upd_k20) == 200 and len(upd_k200) == 200
    assert all(k20[a]["spk"] == k200[b]["spk"] for a, b in zip(upd_k20, upd_k200))
    assert all(c == 10 for c in collections.Counter(upd_k20).values())
    assert all(c == 1 for c in collections.Counter(upd_k200).values())
    assert sorted(x for g in bg_groups for x in g) == list(range(200))
    return {
        "bg_groups": bg_groups,
        "upd_bg_group": upd_bg_group,
        "upd_k20": upd_k20,
        "upd_k200": upd_k200,
    }


def rule_risks_for(p_states: np.ndarray) -> list[dict]:
    Cbits = np.array([0, 0, 1, 1], dtype=int)
    Kbits = np.array([0, 1, 0, 1], dtype=int)
    out = []
    for code in range(16):
        t = np.array([(code >> (3 - i)) & 1 for i in range(4)], dtype=int)
        out.append({
            "truth": "".join(map(str, t)),
            "risk_C": float(np.sum(p_states * (t != Cbits))),
            "risk_K": float(np.sum(p_states * (t != Kbits))),
        })
    return out


def check_additive_convexity_bound(schedule_rows: list[tuple[dict, float]]) -> dict:
    max_grad = 0.0
    total_w = 0.0
    for slot in ("audio", "video"):
        for yk in ("yC", "yK"):
            g = collections.defaultdict(float)
            for r, w in schedule_rows:
                g[(r[slot]["spk"], r[slot]["code"])] += w * (r[yk] - 0.5)
            max_grad = max(max_grad, max(abs(v) for v in g.values()))
    total_w = sum(w for _, w in schedule_rows)
    return {
        "total_weight": float(total_w),
        "max_abs_recording_gradient_at_zero": float(max_grad),
        "convex_nll_ge_ln2_certified": bool(abs(total_w - 1.0) <= 1e-12 and max_grad <= 1e-12),
    }


def gini(counts: list[float]) -> float:
    x = np.sort(np.asarray(counts, dtype=np.float64))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x) / (n * x.sum())) - (n + 1.0) / n)


def exposure_stats(rows: list[tuple[dict, float]]) -> dict:
    rec_cnt = collections.Counter()
    rec_w = collections.defaultdict(float)
    pair_cnt = collections.Counter()
    for r, w in rows:
        a = (r["audio"]["spk"], r["audio"]["code"])
        v = (r["video"]["spk"], r["video"]["code"])
        rec_cnt[a] += 1
        rec_cnt[v] += 1
        rec_w[a] += w
        rec_w[v] += w
        pair_cnt[(a, v)] += 1
    cnts = list(rec_cnt.values())
    ws = list(rec_w.values())
    arr = np.asarray(cnts, dtype=np.float64)
    return {
        "n_unique_recordings": len(rec_cnt),
        "n_unique_ordered_pairs": len(pair_cnt),
        "n_presentations": len(rows),
        "count_min": int(arr.min()),
        "count_median": float(np.median(arr)),
        "count_mean": float(arr.mean()),
        "count_max": int(arr.max()),
        "count_gini": gini(cnts),
        "weight_gini": gini(ws),
        "top_10pct_weight_share": float(np.sum(np.sort(ws)[-max(1, len(ws) // 10):]) / np.sum(ws)),
    }


def audit_nuisances_stream(rows: list[dict], tag: dict) -> list[dict]:
    """Audit categorical (chance dev vs label association) and timing nuisances."""
    out = []
    # Categorical attributes
    for attr, ch in ATTR_CHANCE.items():
        vals_all = np.array([int(r["audio"][attr] == r["video"][attr]) for r in rows], dtype=np.float64)
        by_state = {}
        max_dev = 0.0
        for st in STATE_ORDER:
            sub = [r for r in rows if r["state"] == st]
            if not sub:
                continue
            v = np.array([int(r["audio"][attr] == r["video"][attr]) for r in sub], dtype=np.float64)
            mr = float(v.mean())
            dev = abs(mr - ch)
            max_dev = max(max_dev, dev)
            by_state[st] = mr
        is_const = bool(np.std(vals_all) == 0.0)
        for target in ("yC", "yK"):
            ys = np.array([r[target] for r in rows], dtype=np.int64)
            if len(np.unique(ys)) < 2:
                cond_diff = None
            else:
                cond_diff = float(vals_all[ys == 1].mean() - vals_all[ys == 0].mean())
            out.append({
                **tag,
                "kind": "categorical",
                "feature": attr,
                "target": target,
                "chance": ch,
                "overall_mean": float(vals_all.mean()),
                "is_constant": is_const,
                "max_4state_abs_dev_from_chance": max_dev,
                "passes_03_threshold": bool(max_dev <= THRESHOLD),
                "label_assoc_diff_y1_minus_y0": cond_diff,
                "state_00": by_state.get("00"),
                "state_01": by_state.get("01"),
                "state_10": by_state.get("10"),
                "state_11": by_state.get("11"),
            })
    # Timing attributes (absolute difference |audio - video|)
    for tk in TIMING_KEYS:
        vals_all = np.array([abs(r["audio"][tk] - r["video"][tk]) for r in rows], dtype=np.float64)
        is_const = bool(np.std(vals_all) == 0.0)
        by_state = {}
        for st in STATE_ORDER:
            sub = [r for r in rows if r["state"] == st]
            if sub:
                by_state[st] = float(np.mean([abs(r["audio"][tk] - r["video"][tk]) for r in sub]))
        for target in ("yC", "yK"):
            ys = np.array([r[target] for r in rows], dtype=np.int64)
            cond_diff = None if len(np.unique(ys)) < 2 else float(vals_all[ys == 1].mean() - vals_all[ys == 0].mean())
            out.append({
                **tag,
                "kind": "timing_abs_diff",
                "feature": tk,
                "target": target,
                "chance": None,
                "overall_mean": float(vals_all.mean()),
                "is_constant": is_const,
                "max_4state_abs_dev_from_chance": None,
                "passes_03_threshold": None,
                "label_assoc_diff_y1_minus_y0": cond_diff,
                "state_00": by_state.get("00"),
                "state_01": by_state.get("01"),
                "state_10": by_state.get("10"),
                "state_11": by_state.get("11"),
            })
    return out


def main() -> None:
    t0 = time.time()
    c0 = time.process_time()
    os.makedirs(PRIV_11AR3, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    spec = json.load(open(SPEC_PATH))
    raw = parse_raw()
    hist = json.load(open(HIST_MAN))
    fit_spks = hist["fit_speakers"]
    assert len(fit_spks) == 20
    assert len(raw) == 34000

    # Verify timestamp unit invariant (74,500 samples = 2.98s @ 25,000 Hz)
    end_samples = {v["end_sample"] for v in raw.values()}
    assert end_samples == {74500}, f"Unexpected end samples: {end_samples}"

    # Construct 3 nested assignments using natural random-rate packing (no distinct-letter forcing)
    # Run seeded trials per assignment, selecting the best passing <= 0.03 on k200 (also record k20).
    max_trials_per_assign = 40
    assignments_priv = {}
    assignments_summary = {}

    for ag in range(N_ASSIGN):
        best = None
        for tr in range(max_trials_per_assign):
            rng_pack = np.random.default_rng(10000 * (ag + 1) + tr)
            pool = []
            for s in fit_spks:
                recs_s = [v for (sp, _), v in raw.items() if sp == s]
                blks_s = pack_random_natural_blocks(recs_s, rng_pack)
                for idx, b in enumerate(blks_s):
                    pool.append({**b, "_idx": idx})
            i20 = select_bal(pool, 1, 10, 10, seed=20000 * (ag + 1) + tr)
            f20 = {(pool[j]["spk"], pool[j]["_idx"]) for j in i20}
            i200 = select_bal(pool, 10, 100, 100, forced=f20, seed=30000 * (ag + 1) + tr)
            b20 = [{k: v for k, v in pool[j].items() if k != "_idx"} for j in i20]
            b200 = [{k: v for k, v in pool[j].items() if k != "_idx"} for j in i200]
            d200, det200 = eval_cat_dev_4state(b200, raw)
            d20, det20 = eval_cat_dev_4state(b20, raw)
            cand = {
                "trial": tr,
                "k20_blocks": b20,
                "k200_blocks": b200,
                "k200_max_cat_dev": d200,
                "k20_max_cat_dev": d20,
                "k200_cat_detail": det200,
                "k20_cat_detail": det20,
            }
            if best is None or d200 < best["k200_max_cat_dev"]:
                best = cand
            # Early stop as soon as we find an assignment passing .03 on k200 AND reasonable k20
            if d200 <= THRESHOLD and tr >= 2:
                break
        # Build fixed-bg schedule for this assignment
        sched = build_fixed_bg_schedule(best["k20_blocks"], best["k200_blocks"], seed=50000 + ag)
        assignments_priv[f"assign{ag}"] = {
            "selected_trial": best["trial"],
            "trials_searched": min(max_trials_per_assign, best["trial"] + 1) if best["k200_max_cat_dev"] <= THRESHOLD else max_trials_per_assign,
            "k20_blocks": best["k20_blocks"],
            "k200_blocks": best["k200_blocks"],
            "schedule": sched,
        }
        assignments_summary[f"assign{ag}"] = {
            "selected_trial": best["trial"],
            "k200_max_cat_dev": best["k200_max_cat_dev"],
            "k200_passes_03": bool(best["k200_max_cat_dev"] <= THRESHOLD),
            "k20_max_cat_dev": best["k20_max_cat_dev"],
            "k20_passes_03": bool(best["k20_max_cat_dev"] <= THRESHOLD),
            "k200_attr_max_dev": {a: best["k200_cat_detail"][a]["max_abs_dev"] for a in ATTR_CHANCE},
            "k20_attr_max_dev": {a: best["k20_cat_detail"][a]["max_abs_dev"] for a in ATTR_CHANCE},
        }
        print(
            f"[assign{ag}] trial={best['trial']} k200_max_dev={best['k200_max_cat_dev']:.5f} "
            f"(pass={best['k200_max_cat_dev'] <= THRESHOLD}) {assignments_summary[f'assign{ag}']['k200_attr_max_dev']} "
            f"k20_max_dev={best['k20_max_cat_dev']:.5f} (pass={best['k20_max_cat_dev'] <= THRESHOLD})",
            flush=True,
        )

    # Save private manifest
    manifest_path = os.path.join(PRIV_11AR3, "grid_r3_3assign_24sched_v1.json")
    manifest = {
        "schema_version": "paper_a_a3_11a_r3_manifest_v1",
        "date": "2026-12-28",
        "fit_speakers": fit_spks,
        "dev_speakers": hist["dev_speakers"],
        "eval_speakers": hist["eval_speakers"],
        "assignments": assignments_priv,
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f)

    # Certify ALL 3 assignments x 8 schedules = 24 schedules
    sched_certs = {}
    exposure_audit = {}
    nuisance_rows = []
    crop_diag = {}

    max_p_err_all = 0.0
    max_grad_all = 0.0
    all_24_convex_ok = True
    all_24_bool_ok = True

    for ag in range(N_ASSIGN):
        akey = f"assign{ag}"
        ap = assignments_priv[akey]
        k20, k200, sched = ap["k20_blocks"], ap["k200_blocks"], ap["schedule"]
        k20_sup = [make_supports(b, raw) for b in k20]
        k200_sup = [make_supports(b, raw) for b in k200]

        # Unique recording inventory & pairing coverage for k20 vs k200 distinguishing supports
        rec_k20 = {(b["spk"], r["code"]) for b in k20 for cr in b["cells"].values() for r in cr}
        rec_k200 = {(b["spk"], r["code"]) for b in k200 for cr in b["cells"].values() for r in cr}
        crop_gaps_k200 = [raw[k]["gap_col_to_prep_s"] for k in sorted(rec_k200)]
        arr_gaps = np.asarray(crop_gaps_k200, dtype=np.float64)
        crop_diag[akey] = {
            "n_recordings": len(arr_gaps),
            "median_gap_s": float(np.median(arr_gaps)),
            "frac_overlap_0ms": float(np.mean(arr_gaps < 0.0)),
            "frac_overlap_20ms": float(np.mean(arr_gaps < 0.020)),
            "frac_overlap_50ms": float(np.mean(arr_gaps < 0.050)),
            "frac_overlap_100ms": float(np.mean(arr_gaps < 0.100)),
            "frac_overlap_200ms": float(np.mean(arr_gaps < 0.200)),
        }

        # Nuisance audit by budget, direction, stream (bg vs dist)
        for k_name, upd, sups in [("k20", sched["upd_k20"], k20_sup), ("k200", sched["upd_k200"], k200_sup)]:
            for direction in ("up", "down"):
                bg_rows_plain = []
                dist_rows_plain = []
                for t in range(200):
                    for bi in sched["bg_groups"][sched["upd_bg_group"][t]]:
                        bg_rows_plain.extend(k200_sup[bi][0 if direction == "up" else 1])
                    dist_rows_plain.extend(sups[upd[t]][1 if direction == "up" else 0])
                nuisance_rows.extend(audit_nuisances_stream(bg_rows_plain, {"assign": akey, "budget": k_name, "direction": direction, "stream": "bg"}))
                nuisance_rows.extend(audit_nuisances_stream(dist_rows_plain, {"assign": akey, "budget": k_name, "direction": direction, "stream": "dist"}))

                for alpha in (0.01, 0.10):
                    srows = []
                    dist_weighted = []
                    p_emp = np.zeros(4, dtype=np.float64)
                    for t in range(200):
                        for bi in sched["bg_groups"][sched["upd_bg_group"][t]]:
                            for r in k200_sup[bi][0 if direction == "up" else 1]:
                                w = (1.0 - alpha) / (200.0 * 160.0)
                                srows.append((r, w))
                                p_emp[STATE_ORDER.index(r["state"])] += w
                        for r in sups[upd[t]][1 if direction == "up" else 0]:
                            w = alpha / (200.0 * 16.0)
                            srows.append((r, w))
                            dist_weighted.append((r, w))
                            p_emp[STATE_ORDER.index(r["state"])] += w
                    p_ref = (
                        np.array([(1 - alpha) / 2, alpha / 2, alpha / 2, (1 - alpha) / 2])
                        if direction == "up"
                        else np.array([alpha / 2, (1 - alpha) / 2, (1 - alpha) / 2, alpha / 2])
                    )
                    perr = float(np.max(np.abs(p_emp - p_ref)))
                    max_p_err_all = max(max_p_err_all, perr)
                    conv = check_additive_convexity_bound(srows)
                    max_grad_all = max(max_grad_all, conv["max_abs_recording_gradient_at_zero"])
                    if not conv["convex_nll_ge_ln2_certified"]:
                        all_24_convex_ok = False
                    risks = rule_risks_for(p_emp)
                    zc = [x["truth"] for x in risks if abs(x["risk_C"]) < 1e-12]
                    zk = [x["truth"] for x in risks if abs(x["risk_K"]) < 1e-12]
                    if zc != ["0011"] or zk != ["0101"]:
                        all_24_bool_ok = False
                    skey = f"{akey}|{k_name}|{direction}|a{alpha:.2f}"
                    sched_certs[skey] = {
                        "n_presentations": len(srows),
                        "max_p_err": perr,
                        "zero_risk_C": zc,
                        "zero_risk_K": zk,
                        "n_boolean_rules": len(risks),
                        **conv,
                    }
                    if direction == "up":
                        exposure_audit[f"{akey}|{k_name}|a{alpha:.2f}"] = {
                            "n_k20_unique_recordings": len(rec_k20),
                            "n_k200_unique_recordings": len(rec_k200),
                            "k20_subset_k200": rec_k20.issubset(rec_k200),
                            "distinguishing_only": exposure_stats(dist_weighted),
                            "combined_bg_plus_dist": exposure_stats(srows),
                        }

    # Save nuisance audit CSV
    nuis_csv = os.path.join(P, "A3_11A_R3_NUISANCE_AUDIT.csv")
    fieldnames = [
        "assign", "budget", "direction", "stream", "kind", "feature", "target",
        "chance", "overall_mean", "is_constant", "max_4state_abs_dev_from_chance",
        "passes_03_threshold", "label_assoc_diff_y1_minus_y0",
        "state_00", "state_01", "state_10", "state_11",
    ]
    with open(nuis_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(nuisance_rows)

    all_k200_pass_03 = all(v["k200_passes_03"] for v in assignments_summary.values())
    all_k20_pass_03 = all(v["k20_passes_03"] for v in assignments_summary.values())
    status = "A3_11A_R3_BUILD_VERIFIED" if (len(sched_certs) == 24 and all_24_convex_ok and all_24_bool_ok and max_p_err_all <= 1e-12) else "A3_11A_R3_BUILD_FAILED"

    receipt = {
        "schema_version": "paper_a_a3_11a_r3_build_receipt_v1",
        "status": status,
        "date": "2026-12-28",
        "manifest_path": manifest_path,
        "manifest_sha256": sha_file(manifest_path),
        "spec_sha256": sha_file(SPEC_PATH),
        "n_raw_alignments": len(raw),
        "timestamp_end_sample_unique": sorted(end_samples),
        "n_assignments": N_ASSIGN,
        "n_schedules_certified": len(sched_certs),
        "all_24_convex_nll_ge_ln2_certified": all_24_convex_ok,
        "all_24_boolean_singleton_certified": all_24_bool_ok,
        "max_p_err_all_24": float(max_p_err_all),
        "max_abs_recording_gradient_at_zero_all_24": float(max_grad_all),
        "all_3_assignments_k200_pass_03": all_k200_pass_03,
        "all_3_assignments_k20_pass_03": all_k20_pass_03,
        "assignments_summary": assignments_summary,
        "crop_boundary_diagnostics": crop_diag,
        "exposure_audit": exposure_audit,
        "schedules": sched_certs,
        "nuisance_audit_csv": "acmmm/paper_a/A3_11A_R3_NUISANCE_AUDIT.csv",
        "n_nuisance_rows": len(nuisance_rows),
        "cpu_seconds": time.process_time() - c0,
        "wall_seconds": time.time() - t0,
    }
    rec_path = os.path.join(R, "A3_11A_R3_BUILD_RECEIPT.json")
    with open(rec_path, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"STATUS={status} n_sched={len(sched_certs)} max_p_err={max_p_err_all:.3e} max_grad={max_grad_all:.3e} k200_pass_03={all_k200_pass_03} k20_pass_03={all_k20_pass_03} wall={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
