#!/usr/bin/env python3
"""PB-B2A-R1 — Bounded real-data verification checks (event regimes A/B/C, exact LL decomp, node-perm)."""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter

import numpy as np

THIS = os.path.dirname(os.path.abspath(__file__))
PBB2A_DIR = os.path.join(os.path.dirname(THIS), "pbb2a")
sys.path.insert(0, THIS)
sys.path.insert(0, PBB2A_DIR)

import pbb2ar1_repaired_lib as R
import pbb2a_run as H  # historical loader/feature reuse ONLY for exact replay comparison


def main():
    t0 = time.perf_counter()
    # 1) Reconstruct permitted events & classify regimes A/B/C across h=1,3,5
    regime_counts = {str(h): Counter() for h in (1, 3, 5)}
    events = []
    for u in H.PERMITTED:
        sessions = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else H.SESSIONS_5
        for s in sessions:
            scen = H._scenario(u, s)
            rows = H._load_op1hz(u, s)
            runs, _ = H._extract_runs(rows)
            ts_k, kp_k, bb_k = H._load_kpt_session(u, s)
            atr_s = H._load_atr_session(u, s) if u in H.U02_USERS else None
            for i in range(len(runs) - 1):
                cur_op, cur_box, cur_ts, cur_te, cur_dur, cur_el = runs[i]
                nxt_op, nxt_box, nxt_ts, nxt_te, nxt_dur, nxt_el = runs[i + 1]
                if cur_box != nxt_box:
                    continue
                h1 = (runs[i - 1][0],) if i >= 1 and runs[i - 1][1] == cur_box else ()
                box_start_ms = cur_ts - int(cur_el * 1000)
                ev = {
                    "user": u, "cohort": "S1" if u in H.S1_USERS else "U02",
                    "session": s, "scenario": scen, "box": cur_box,
                    "cur": cur_op, "nxt": nxt_op, "h1": h1,
                    "is_can": (nxt_op == H.OPS[(H.OP_TO_IDX[cur_op] + 1) % H.K]),
                    "w3": None,
                }
                for h in (1, 3, 5):
                    reg = R.classify_event_regime(nxt_ts, cur_ts, box_start_ms, h, 3000)
                    for rk in ("A_historical_oracle", "B_cutoff_valid", "C_full_window_cur_op", "crosses_earlier_op"):
                        if reg[rk]:
                            regime_counts[str(h)][rk] += 1
                    if h == 3 and reg["A_historical_oracle"]:
                        kv, _, _ = H._extract_kpt_feat(ts_k, kp_k, bb_k, reg["t_lo"], reg["t_hi"])
                        iv, _ = (H._extract_imu_feat(atr_s, reg["t_lo"], reg["t_hi"]) if atr_s is not None else (None, 0))
                        if kv is not None and (u in H.S1_USERS or iv is not None):
                            ev["w3"] = {"vis": kv, "imu": iv, "reg_B": reg["B_cutoff_valid"], "reg_C": reg["C_full_window_cur_op"]}
                events.append(ev)

    # 2) Exact 5-way LL decomposition of h=3s history_visual vs history (audited L-BFGS-B KKT!)
    s1 = [e for e in events if e["cohort"] == "S1" and e["w3"] is not None]
    u02 = [e for e in events if e["cohort"] == "U02" and e["w3"] is not None]
    s1_edges = Counter((e["cur"], e["nxt"]) for e in s1)

    def make_X(evs, use_vis, sc=None):
        parts = [H._hist_features(evs)]
        if use_vis:
            parts.append(np.asarray([e["w3"]["vis"] for e in evs], dtype=np.float64))
        X = np.concatenate(parts, axis=1)
        if sc is None:
            mu = X.mean(0); sd = np.maximum(X.std(0), 1e-8)
            return (X - mu) / sd, (mu, sd)
        return (X - sc[0]) / sc[1], sc

    y_s1 = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in s1], dtype=np.int64)
    y_u02 = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in u02], dtype=np.int64)
    is_can = np.asarray([e["is_can"] for e in u02], dtype=bool)
    s1_cnt = np.asarray([s1_edges[(e["cur"], e["nxt"])] for e in u02], dtype=np.int64)

    Xtr_h, sc_h = make_X(s1, False)
    Xte_h, _ = make_X(u02, False, sc_h)
    Wh, bh, aud_h = R.fit_logreg_l2_audited(Xtr_h, y_s1, C=1.0, n_classes=H.K)
    Ph = H._pred_proba(Xte_h, Wh, bh)

    Xtr_hv, sc_hv = make_X(s1, True)
    Xte_hv, _ = make_X(u02, True, sc_hv)
    Whv, bhv, aud_hv = R.fit_logreg_l2_audited(Xtr_hv, y_s1, C=1.0, n_classes=H.K)
    Phv = H._pred_proba(Xte_hv, Whv, bhv)

    ll_decomp = R.decompose_ll_delta(Ph, Phv, y_u02, is_can, s1_cnt)

    # 3) Repaired worker-stratified node-level permutation at h=3s (regime A & regime C)
    def run_sim(evs_sub):
        Xv = np.asarray([e["w3"]["vis"] for e in evs_sub], dtype=np.float64)
        Xi = np.asarray([e["w3"]["imu"] for e in evs_sub], dtype=np.float64)
        Xv = (Xv - Xv.mean(0)) / np.maximum(Xv.std(0), 1e-8)
        Xi = (Xi - Xi.mean(0)) / np.maximum(Xi.std(0), 1e-8)
        ys = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in evs_sub], dtype=np.int64)
        strata = [(e["scenario"], e["user"], e["cur"], e["h1"]) for e in evs_sub]
        boxes = [(e["user"], e["session"], e["box"]) for e in evs_sub]
        return R.stratified_similarity_and_cross_modal(Xv, Xi, ys, strata, boxes, n_perm=1000, seed=42)

    sim_regA = run_sim(u02)
    sim_regC = run_sim([e for e in u02 if e["w3"]["reg_C"]])

    out = {
        "schema": "pbb2ar1-bounded-checks-v1",
        "regime_counts_by_horizon": {k: dict(v) for k, v in regime_counts.items()},
        "logreg_kkt_audits_h3_C1": {"history": aud_h, "history_visual": aud_hv},
        "exact_ll_decomposition_h3_hv_minus_h": ll_decomp,
        "within_worker_node_perm_h3_regime_A": sim_regA,
        "within_worker_node_perm_h3_regime_C": sim_regC,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    with open(os.path.join(THIS, "CMJ_PBB2AR1_BOUNDED_CHECKS.json"), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")

    print(
        f"PBB2AR1_CHECKS d_all={ll_decomp['d_all']:+.4f} "
        f"seen={ll_decomp['by_s1_support']['seen_all']['pct_of_total']}% "
        f"unseen={ll_decomp['by_s1_support']['unseen_0']['pct_of_total']}% "
        f"regA_vis_ctx={sim_regA['context_balanced']['vis_obs']:+.4f}(p={sim_regA['context_balanced']['vis_p_one_sided']}) "
        f"regA_cm={sim_regA['cross_modal_node_perm']['spearman_obs']:+.4f}(p={sim_regA['cross_modal_node_perm']['p_one_sided']}) "
        f"wall={out['wall_s']}s"
    )


if __name__ == "__main__":
    main()
