"""A3-9C analysis from saved logits only: metrics, identities, controls, primary jackknife contrasts."""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import sys
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata, t as tdist

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_R = os.path.join(DATA, "paper_a-a3_9b_r")
PRIV = os.path.join(DATA, "paper_a-a3_9c")
PROTO = os.path.join(P, "A3_9C_FROZEN_PROTOCOL.json")
TRAIN_RECEIPT = os.path.join(R, "A3_9C_TRAINING_RECEIPT.json")
OUT_RECEIPT = os.path.join(R, "A3_9C_RESULTS_RECEIPT.json")
OUT_PRIVATE = os.path.join(PRIV, "analysis_private_v1.json")
DESIGNS = ["unrestricted_intensity_slot_sentence", "xx_slot_sentence"]
PRIMARY = "unrestricted_intensity_slot_sentence"
SENSITIVITY = "xx_slot_sentence"
ARMS = ["ADD2", "FUSE2"]
SEEDS = [42, 1027, 3407, 67, 666]
Q_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
FIXED = ["source_select", "source_assess", "development_assess"]
EPS = 1e-12
TOL_ID = 1e-9
TOL_ADD = 1e-4


def sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def qtag(q: float) -> str:
    return f"q{q:g}"


def fit_temperature(s: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    s = np.asarray(s, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    def obj(log_t):
        T = math.exp(float(log_t)); p = 1.0 / (1.0 + np.exp(-s / T)); pc = np.clip(p, EPS, 1.0 - EPS)
        return float(np.mean(-(y * np.log(pc) + (1 - y) * np.log(1 - pc))))
    res = minimize_scalar(obj, bounds=(-2.0, 3.0), method="bounded", options={"xatol": 1e-10})
    return {"T": float(math.exp(float(res.x))), "logT": float(res.x), "success": bool(res.success),
            "nll_at_T": obj(res.x), "nll_T1": obj(0.0)}


def load_fixed_meta(design: str) -> dict[str, Any]:
    mp = json.load(open(os.path.join(PRIV_R, f"manifest_{design}_private_v1.json")))
    out = {}
    for role in FIXED:
        rows = mp["fixed"][role]["rows"]
        blocks = sorted(mp["fixed"][role]["blocks"], key=lambda b: b["block_id"])
        bmap = {b["block_id"]: b for b in blocks}
        # row blocks should be contiguous 16 rows in block order
        bids = [r["block_id"] for r in rows]
        block_order = []
        block_row_idx = []
        for i, bid in enumerate(bids):
            if not block_order or block_order[-1] != bid:
                block_order.append(bid); block_row_idx.append([])
            block_row_idx[-1].append(i)
        if len(block_order) != len(blocks) or any(len(x) != 16 for x in block_row_idx):
            raise ValueError("unexpected fixed row blocking")
        out[role] = {
            "rows": rows,
            "blocks": blocks,
            "block_ids": block_order,
            "block_row_idx": block_row_idx,
            "E": np.asarray([int(r["E"]) for r in rows], dtype=np.int64),
            "S": np.asarray([int(r["S"]) for r in rows], dtype=np.int64),
            "state": np.asarray([str(r["state"]) for r in rows]),
            "block_id_arr": np.asarray(bids),
            "blocks_speaker_pair": {b["block_id"]: b["speaker_pair"] for b in blocks},
        }
    return out


def auc_score(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y); s = np.asarray(s, dtype=np.float64)
    pos = y == 1; neg = y == 0
    n1 = int(pos.sum()); n0 = int(neg.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def compute_metrics(logits: np.ndarray, fd: dict[str, Any], return_blocks: bool = False) -> dict[str, Any]:
    """Block-equal evaluation metrics on fixed role rows (16 rows/block)."""
    z = np.asarray(logits, dtype=np.float64)
    s = z[:, 1] - z[:, 0]
    yE = fd["E"]; yS = fd["S"]; y1S = 1 - yS
    blocks = fd["block_row_idx"]; M = len(blocks)
    agg = {}
    # row arrays
    pred = (s >= 0.0).astype(np.int64)
    p = 1.0 / (1.0 + np.exp(-np.clip(s, -700, 700)))
    targets = {"E": yE, "S": yS, "1-S": y1S}
    block_u = {}; block_nll = {}; block_auc = {}; block_acc = {}; block_bal = {}
    block_m = np.zeros((M, 4), dtype=np.float64)
    block_pstate = np.zeros((M, 4), dtype=np.float64)
    block_agree = {}
    block_conf = {}
    blk_metrics = []
    for b_i, idx in enumerate(blocks):
        idx = np.asarray(idx)
        sb = s[idx]
        Eb = yE[idx]; Sb = yS[idx]
        m_b = {}
        for k, (e, ss) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
            mask = (Eb == e) & (Sb == ss)
            block_m[b_i, k] = float(np.mean(sb[mask]))
            block_pstate[b_i, k] = float(np.mean(p[idx][mask]))
        for tname, y in targets.items():
            yb = y[idx]
            loss = np.logaddexp(0.0, sb) - yb * sb
            nll_b = float(np.mean(loss))
            u_b = math.log(2.0) - nll_b
            pred_b = pred[idx]
            acc_b = float(np.mean(pred_b == yb))
            pos = yb == 1; neg = yb == 0
            tpr = float(np.mean(pred_b[pos] == 1)) if np.any(pos) else float("nan")
            tnr = float(np.mean(pred_b[neg] == 0)) if np.any(neg) else float("nan")
            bal_b = float(0.5 * (tpr + tnr))
            auc_b = auc_score(yb, sb)
            m_b[tname] = {"nll": nll_b, "U": u_b, "acc": acc_b, "bal_acc": bal_b, "auroc": auc_b}
        # agreement/conflict states
        agree_mask = np.isin(fd["state"][idx], ["00", "11"])
        conf_mask = ~agree_mask
        for grpname, mask in (("agreement", agree_mask), ("conflict", conf_mask)):
            for tname, y in (("E", Eb), ("S", Sb)):
                yg = y[mask]; sg = sb[mask]
                loss = np.logaddexp(0.0, sg) - yg * sg
                nll = float(np.mean(loss)); u = math.log(2.0) - nll
                acc = float(np.mean(pred[idx][mask] == yg))
                m_b[f"{tname}_{grpname}"] = {"nll": nll, "U": u, "acc": acc}
            m_b[f"p_{grpname}"] = float(np.mean(p[idx][mask]))
        m_b["m_state"] = block_m[b_i].tolist()
        m_b["p_state"] = block_pstate[b_i].tolist()
        # state means effects per block
        m = block_m[b_i]
        m_b["DE"] = float((m[2] + m[3] - m[0] - m[1]) / 2.0)
        m_b["DS"] = float((m[1] + m[3] - m[0] - m[2]) / 2.0)
        m_b["DES"] = float(m[3] - m[2] - m[1] + m[0])
        blk_metrics.append(m_b)
    # aggregate block-equal means
    def bmean(keypath):
        vals = []
        for m_b in blk_metrics:
            v = m_b
            for k in keypath:
                v = v[k]
            vals.append(v)
        return float(np.mean(vals))
    for tname in ["E", "S", "1-S"]:
        for key in ["nll", "U", "acc", "bal_acc", "auroc"]:
            agg[f"{key}_{tname}"] = bmean([tname, key])
    for tname in ["E", "S"]:
        for grp in ["agreement", "conflict"]:
            for key in ["nll", "U", "acc"]:
                agg[f"{key}_{tname}_{grp}"] = bmean([f"{tname}_{grp}", key])
    for grp in ["agreement", "conflict"]:
        agg[f"p_{grp}"] = bmean([f"p_{grp}"])
    # state means aggregate block-equal
    m_es = block_m.mean(axis=0)
    p_es = block_pstate.mean(axis=0)
    agg["m_raw_00"] = float(m_es[0]); agg["m_raw_01"] = float(m_es[1]); agg["m_raw_10"] = float(m_es[2]); agg["m_raw_11"] = float(m_es[3])
    agg["m_half_00"] = float(m_es[0] / 2); agg["m_half_01"] = float(m_es[1] / 2); agg["m_half_10"] = float(m_es[2] / 2); agg["m_half_11"] = float(m_es[3] / 2)
    DE = float((m_es[2] + m_es[3] - m_es[0] - m_es[1]) / 2.0)
    DS = float((m_es[1] + m_es[3] - m_es[0] - m_es[2]) / 2.0)
    DES = float(m_es[3] - m_es[2] - m_es[1] + m_es[0])
    agg["DE_raw"] = DE; agg["DS_raw"] = DS; agg["DES_raw"] = DES
    agg["DE_half"] = DE / 2.0; agg["DS_half"] = DS / 2.0; agg["DES_half"] = DES / 2.0
    # identity residuals
    lhs = agg["U_E"] - agg["U_S"]
    raw_div4 = (DE - DS) / 4.0
    raw_div2 = (DE - DS) / 2.0
    half_div2 = (agg["DE_half"] - agg["DS_half"]) / 2.0
    agg["identity_lhs_UE_minus_US"] = float(lhs)
    agg["identity_rhs_raw_div4"] = float(raw_div4)
    agg["identity_residual_raw_div4"] = float(lhs - raw_div4)
    agg["identity_rhs_raw_requested_div2"] = float(raw_div2)
    agg["identity_residual_raw_requested_div2"] = float(lhs - raw_div2)
    agg["identity_rhs_half_div2"] = float(half_div2)
    agg["identity_residual_half_div2"] = float(lhs - half_div2)
    # empirical state probabilities and predicted p per state
    counts = collections.Counter(fd["state"].tolist())
    n = len(s)
    agg["emp_state_prob"] = {k: counts.get(k, 0) / n for k in ["00", "01", "10", "11"]}
    agg["pred_p_state"] = {"00": float(p_es[0]), "01": float(p_es[1]), "10": float(p_es[2]), "11": float(p_es[3])}
    if return_blocks:
        agg["_block_m"] = block_m
        agg["_block_pstate"] = block_pstate
        agg["_block_DE"] = np.array([m["DE"] for m in blk_metrics])
        agg["_block_DS"] = np.array([m["DS"] for m in blk_metrics])
        agg["_block_DES"] = np.array([m["DES"] for m in blk_metrics])
        agg["_block_UE"] = np.array([m["E"]["U"] for m in blk_metrics])
        agg["_block_US"] = np.array([m["S"]["U"] for m in blk_metrics])
        agg["_block_metrics"] = blk_metrics
    return agg


def load_logits_npz(path: str) -> dict[str, np.ndarray]:
    d = np.load(path)
    return {k: d[k] for k in d.files}


def holm_three(pvals: dict[str, float]) -> dict[str, Any]:
    order = sorted(pvals, key=lambda k: pvals[k])
    m = len(order); adj = {}; running = 0.0
    for i, k in enumerate(order):
        val = min(1.0, (m - i) * pvals[k])
        running = max(running, val)
        adj[k] = running
    return {"ordered": order, "holm_p": adj, "reject_0.05": {k: bool(adj[k] < 0.05) for k in order}}


def main() -> None:
    proto = json.load(open(PROTO)); pre = json.load(open(os.path.join(R, "A3_9C_PREFLIGHT_RECEIPT.json")))
    train = json.load(open(TRAIN_RECEIPT))
    checks = {"protocol_pin": sha(PROTO) == pre["protocol_sha256"], "training_verified": train["status"] == "A3_9C_TRAINING_VERIFIED" and len(train["runs"]) == 150}
    fixed_meta = {d: load_fixed_meta(d) for d in DESIGNS}
    # store per-run metrics
    primary_metrics = {d: {a: {qt: {} for qt in [qtag(q) for q in Q_GRID]} for a in ARMS} for d in DESIGNS}
    secondary_metrics = {d: {a: {qt: {} for qt in [qtag(q) for q in Q_GRID]} for a in ARMS} for d in DESIGNS}
    control_metrics = {d: {} for d in DESIGNS}
    per_block_needed = {}
    max_identity = {"raw_div4": 0.0, "raw_requested_div2": 0.0, "half_div2": 0.0}
    identity_fail_counts = collections.Counter()
    add2_stats = {"max_UE": -1e9, "min_UE": 1e9, "max_abs_DE_raw": 0.0, "max_abs_DS_raw": 0.0, "max_abs_DES_raw": 0.0,
                  "max_abs_DE_half": 0.0, "max_abs_DS_half": 0.0, "max_abs_DES_half": 0.0,
                  "violations_UE_le_0": 0, "violations_contrasts_zero": 0, "n_runs": 0}
    temp_diffs = []
    learning_summary = {d: {a: {} for a in ARMS} for d in DESIGNS}
    private = {"schema_version": "paper_a_a3_9c_analysis_private_v1", "runs": {}, "primary_block_values": {}, "sensitivity_block_values": {}}
    elapsed_epochs = [1, 2, 5, 10, 20, 30, 50, 75, 100]
    for design in DESIGNS:
        fd = fixed_meta[design]["development_assess"]
        for arm in ARMS:
            for q in Q_GRID:
                qt = qtag(q)
                for seed in SEEDS:
                    run_dir = os.path.join(PRIV, "runs", design, arm, "E", qt, f"seed{seed}")
                    meta = json.load(open(os.path.join(run_dir, "meta.json")))
                    if meta.get("status") != "complete":
                        checks["all_runs_loaded"] = False
                    npz = load_logits_npz(os.path.join(run_dir, "logits.npz"))
                    # primary fixed epoch20 dev metrics
                    need_blocks = arm == "FUSE2"
                    pm = compute_metrics(npz["development_assess_epoch20"], fd, return_blocks=need_blocks)
                    if need_blocks:
                        per_block_needed[(design, arm, qt, seed)] = pm
                        if design == PRIMARY:
                            private["primary_block_values"][f"{arm}|{qt}|seed{seed}"] = {
                                "block_DE": pm["_block_DE"].tolist(), "block_DS": pm["_block_DS"].tolist(),
                                "block_DES": pm["_block_DES"].tolist(), "block_UE": pm["_block_UE"].tolist(),
                                "block_US": pm["_block_US"].tolist()}
                        else:
                            private["sensitivity_block_values"][f"{arm}|{qt}|seed{seed}"] = {
                                "block_DE": pm["_block_DE"].tolist(), "block_DS": pm["_block_DS"].tolist(),
                                "block_DES": pm["_block_DES"].tolist(), "block_UE": pm["_block_UE"].tolist(),
                                "block_US": pm["_block_US"].tolist()}
                    # strip private arrays before storing
                    pm_pub = {k: v for k, v in pm.items() if not k.startswith("_")}
                    primary_metrics[design][arm][qt][str(seed)] = pm_pub
                    # identity residuals
                    for key, val in [("raw_div4", pm["identity_residual_raw_div4"]), ("raw_requested_div2", pm["identity_residual_raw_requested_div2"]), ("half_div2", pm["identity_residual_half_div2"])]:
                        max_identity[key] = max(max_identity[key], abs(val))
                    if abs(pm["identity_residual_raw_div4"]) > TOL_ID:
                        identity_fail_counts["raw_div4"] += 1
                    if abs(pm["identity_residual_half_div2"]) > TOL_ID:
                        identity_fail_counts["half_div2"] += 1
                    if abs(pm["identity_residual_raw_requested_div2"]) > TOL_ID:
                        identity_fail_counts["raw_requested_div2"] += 1
                    # ADD2 checks: epoch20 dev + secondary raw dev
                    if arm == "ADD2":
                        add2_stats["n_runs"] += 1
                        add2_stats["max_UE"] = max(add2_stats["max_UE"], pm["U_E"])
                        add2_stats["min_UE"] = min(add2_stats["min_UE"], pm["U_E"])
                        if pm["U_E"] > TOL_ADD:
                            add2_stats["violations_UE_le_0"] += 1
                        for key, targetkey in [("DE_raw", "max_abs_DE_raw"), ("DS_raw", "max_abs_DS_raw"), ("DES_raw", "max_abs_DES_raw"),
                                               ("DE_half", "max_abs_DE_half"), ("DS_half", "max_abs_DS_half"), ("DES_half", "max_abs_DES_half")]:
                            add2_stats[targetkey] = max(add2_stats[targetkey], abs(pm[key]))
                        if max(abs(pm["DE_raw"]), abs(pm["DS_raw"]), abs(pm["DES_raw"])) > TOL_ADD:
                            add2_stats["violations_contrasts_zero"] += 1
                    # secondary raw and calibrated
                    sec_raw = compute_metrics(npz["development_assess_secondary"], fd, return_blocks=False)
                    T_meta = meta["secondary"]["temperature"]
                    s_assess = npz["source_assess_secondary"][:, 1].astype(np.float64) - npz["source_assess_secondary"][:, 0].astype(np.float64)
                    Tfit = fit_temperature(s_assess, fixed_meta[design]["source_assess"]["E"])
                    temp_diffs.append(abs(Tfit["T"] - T_meta))
                    s_cal = (npz["development_assess_secondary"][:, 1].astype(np.float64) - npz["development_assess_secondary"][:, 0].astype(np.float64)) / Tfit["T"]
                    # calibrated metrics via synthetic logits [0,s_cal]
                    cal_logits = np.stack([np.zeros_like(s_cal), s_cal], axis=1)
                    sec_cal = compute_metrics(cal_logits, fd, return_blocks=False)
                    sec_pub = {
                        "selected_epoch": int(meta["secondary"]["selected_epoch"]),
                        "historical_stop_epoch": meta["secondary"]["historical_stop_epoch"],
                        "selected_source_select_nll": float(meta["secondary"]["selected_select_nll"]),
                        "temperature_meta": float(T_meta), "temperature_recomputed": float(Tfit["T"]),
                        "raw": {k: sec_raw[k] for k in ["U_E", "U_S", "U_1-S", "nll_E", "nll_S", "auroc_E", "auroc_S", "acc_E", "acc_S", "bal_acc_E", "bal_acc_S", "DE_raw", "DS_raw", "DES_raw"]},
                        "calibrated": {k: sec_cal[k] for k in ["U_E", "U_S", "U_1-S", "nll_E", "nll_S", "auroc_E", "auroc_S", "acc_E", "acc_S", "bal_acc_E", "bal_acc_S"]},
                    }
                    secondary_metrics[design][arm][qt][str(seed)] = sec_pub
                    # history summary
                    hist = meta["history"]
                    by_ep = {int(h["epoch"]): h for h in hist}
                    arr_train = [float(by_ep[e]["train_loss"]) for e in elapsed_epochs if e in by_ep]
                    arr_sel = [float(by_ep[e]["select_nll"]) for e in elapsed_epochs if e in by_ep]
                    learning_summary[design][arm].setdefault(qt, {})[str(seed)] = {
                        "epochs": [e for e in elapsed_epochs if e in by_ep],
                        "train_loss": arr_train, "select_nll": arr_sel,
                        "selected_epoch": int(meta["secondary"]["selected_epoch"]),
                        "temperature": float(T_meta), "epochs_run": len(hist)}
                    private["runs"][f"{design}|{arm}|E|{qt}|seed{seed}"] = {"primary": pm_pub, "secondary": sec_pub}
        # speaker positive control FUSE2 target S q=.5
        for seed in SEEDS:
            run_dir = os.path.join(PRIV, "runs", design, "FUSE2", "S", "q0.5", f"seed{seed}")
            meta = json.load(open(os.path.join(run_dir, "meta.json")))
            npz = load_logits_npz(os.path.join(run_dir, "logits.npz"))
            roles_m = {}
            for role in FIXED:
                fd_r = fixed_meta[design][role]
                m = compute_metrics(npz[f"{role}_epoch20"], fd_r, return_blocks=False)
                roles_m[role] = {k: m[k] for k in ["U_E", "U_S", "U_1-S", "nll_E", "nll_S", "nll_1-S", "auroc_E", "auroc_S", "acc_E", "acc_S", "bal_acc_E", "bal_acc_S", "DE_raw", "DS_raw", "DES_raw", "pred_p_state"]}
            control_metrics[design][str(seed)] = {"arm": "FUSE2", "target": "S", "q": 0.5, "epochs_run": meta["epochs_run"],
                                                  "init_encoder_hash": meta["init_encoder_hash"], "roles": roles_m}
    checks["all_runs_loaded"] = checks.get("all_runs_loaded", True)
    checks["identity_raw_div4"] = max_identity["raw_div4"] <= TOL_ID
    checks["identity_half_div2"] = max_identity["half_div2"] <= TOL_ID
    checks["temperature_recompute"] = max(temp_diffs) <= 1e-8 if temp_diffs else False
    checks["add2_UE_le0"] = add2_stats["violations_UE_le_0"] == 0
    checks["add2_contrasts_zero"] = add2_stats["violations_contrasts_zero"] == 0 and max(add2_stats["max_abs_DE_raw"], add2_stats["max_abs_DS_raw"], add2_stats["max_abs_DES_raw"]) <= TOL_ADD
    # primary fixed-budget contrasts
    def contrasts_for_design(design: str) -> dict[str, Any]:
        fd = fixed_meta[design]["development_assess"]
        blocks_meta = fd["blocks"]
        block_ids = fd["block_ids"]
        M = len(block_ids)
        speakers = sorted({s for b in blocks_meta for s in b["speaker_pair"]}, key=int)
        G = len(speakers)
        incident = {sp: [i for i, b in enumerate(blocks_meta) if sp in b["speaker_pair"]] for sp in speakers}
        # per-seed per-block metrics for FUSE2 epoch20
        seed_data = {}
        for seed in SEEDS:
            mdat = {}
            for q in [0.0, 0.5, 1.0]:
                pm = per_block_needed[(design, "FUSE2", qtag(q), seed)]
                mdat[q] = pm
            h1 = mdat[0.0]["_block_DS"] - mdat[1.0]["_block_DS"]
            h2 = mdat[0.5]["_block_UE"] - 0.5 * (mdat[0.0]["_block_UE"] + mdat[1.0]["_block_UE"])
            h3 = mdat[0.5]["_block_UE"]
            seed_data[seed] = {"H1": h1, "H2": h2, "H3": h3}
        out = {"design": design, "G_speakers": G, "n_blocks": M, "contrasts": {}}
        for H in ["H1", "H2", "H3"]:
            mat = np.stack([seed_data[s][H] for s in SEEDS], axis=0)  # [5,M]
            c_b = mat.mean(axis=0)
            theta_full = float(c_b.mean())
            per_seed = {str(s): float(seed_data[s][H].mean()) for s in SEEDS}
            seed_vals = list(per_seed.values())
            loo_vals = []
            for sp in speakers:
                keep = np.ones(M, dtype=bool)
                keep[incident[sp]] = False
                loo_vals.append(float(c_b[keep].mean()))
            loo_arr = np.array(loo_vals)
            theta_bar = float(loo_arr.mean())
            se_j = float(math.sqrt((G - 1) / G * np.sum((loo_arr - theta_bar) ** 2))) if G > 1 else float("nan")
            theta_j = float(G * theta_full - (G - 1) * theta_bar)
            if se_j > 0:
                t_val = theta_full / se_j; p_one = float(tdist.sf(t_val, df=G - 1))
                t_j = theta_j / se_j; p_j = float(tdist.sf(t_j, df=G - 1))
            else:
                t_val = float("inf") if theta_full > 0 else (-float("inf") if theta_full < 0 else 0.0)
                p_one = 0.0 if theta_full > 0 else 1.0
                t_j = t_val; p_j = p_one
            out["contrasts"][H] = {
                "theta_full": theta_full, "theta_bias_corrected_jackknife": theta_j,
                "per_seed_effects": per_seed, "seed_min": float(min(seed_vals)), "seed_max": float(max(seed_vals)),
                "seed_range": float(max(seed_vals) - min(seed_vals)),
                "block_seed_averaged": [float(x) for x in c_b], "block_index_anonymized": list(range(1, M + 1)),
                "block_positive_count": int(np.sum(c_b > 0)), "block_negative_count": int(np.sum(c_b < 0)),
                "block_mean": theta_full, "block_min": float(c_b.min()), "block_max": float(c_b.max()),
                "loo_speaker_values": [float(x) for x in loo_vals],
                "loo_min": float(loo_arr.min()), "loo_max": float(loo_arr.max()), "loo_range": float(loo_arr.max() - loo_arr.min()),
                "loo_speaker_min_index": int(np.argmin(loo_arr)) + 1, "loo_speaker_max_index": int(np.argmax(loo_arr)) + 1,
                "jackknife_se": se_j, "t_full": float(t_val), "p_one_sided": p_one,
                "t_bias_corrected": float(t_j), "p_one_sided_bias_corrected": p_j,
                "df": G - 1,
            }
        primary = design == PRIMARY
        hres = holm_three({H: out["contrasts"][H]["p_one_sided"] for H in ["H1", "H2", "H3"]})
        out["holm3"] = hres
        out["primary_or_descriptive"] = "primary_Holm3" if primary else "sensitivity_descriptive"
        out["decisions"] = {H: {"point_positive": bool(out["contrasts"][H]["theta_full"] > 0),
                                "raw_p_one_sided": out["contrasts"][H]["p_one_sided"],
                                "holm_p_one_sided": hres["holm_p"][H],
                                "reject_holm_0.05": bool(hres["reject_0.05"][H])}
                            for H in ["H1", "H2", "H3"]}
        return out
    primary_contrasts = contrasts_for_design(PRIMARY)
    sensitivity_contrasts = contrasts_for_design(SENSITIVITY)
    # aggregate q-response tables: seed mean/std for key metrics
    q_tables = {}
    for design in DESIGNS:
        q_tables[design] = {}
        for arm in ARMS:
            q_tables[design][arm] = {}
            for q in Q_GRID:
                qt = qtag(q)
                keys = ["U_E", "U_S", "U_1-S", "nll_E", "nll_S", "nll_1-S", "auroc_E", "auroc_S", "auroc_1-S", "acc_E", "acc_S", "acc_1-S", "bal_acc_E", "bal_acc_S", "bal_acc_1-S", "DE_raw", "DS_raw", "DES_raw", "DE_half", "DS_half", "DES_half", "U_E_agreement", "U_E_conflict", "U_S_agreement", "U_S_conflict", "acc_E_agreement", "acc_E_conflict", "acc_S_agreement", "acc_S_conflict", "p_agreement", "p_conflict"]
                vals = {k: [] for k in keys}
                for seed in SEEDS:
                    m = primary_metrics[design][arm][qt][str(seed)]
                    for k in keys:
                        vals[k].append(float(m[k]))
                q_tables[design][arm][qt] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                                                  "min": float(np.min(v)), "max": float(np.max(v))} for k, v in vals.items()}
                # state means/pred p aggregate across seeds
                st = {}
                for state, mkeys, pkeys in [("00", "m_raw_00", "pred_p_state"), ("01", "m_raw_01", "pred_p_state"), ("10", "m_raw_10", "pred_p_state"), ("11", "m_raw_11", "pred_p_state")]:
                    st[state] = {"m_raw_mean": float(np.mean([primary_metrics[design][arm][qt][str(s)][mkeys] for s in SEEDS])),
                                 "m_raw_std": float(np.std([primary_metrics[design][arm][qt][str(s)][mkeys] for s in SEEDS], ddof=1)),
                                 "pred_p_mean": float(np.mean([primary_metrics[design][arm][qt][str(s)]["pred_p_state"][state] for s in SEEDS])),
                                 "pred_p_std": float(np.std([primary_metrics[design][arm][qt][str(s)]["pred_p_state"][state] for s in SEEDS], ddof=1))}
                q_tables[design][arm][qt]["state_table"] = st
    # secondary aggregate summary
    secondary_summary = {}
    for design in DESIGNS:
        secondary_summary[design] = {}
        for arm in ARMS:
            secondary_summary[design][arm] = {}
            for q in Q_GRID:
                qt = qtag(q)
                secs = [secondary_metrics[design][arm][qt][str(s)] for s in SEEDS]
                secondary_summary[design][arm][qt] = {
                    "selected_epoch_mean": float(np.mean([x["selected_epoch"] for x in secs])),
                    "selected_epoch_min": int(min(x["selected_epoch"] for x in secs)), "selected_epoch_max": int(max(x["selected_epoch"] for x in secs)),
                    "temperature_mean": float(np.mean([x["temperature_recomputed"] for x in secs])),
                    "temperature_min": float(min(x["temperature_recomputed"] for x in secs)), "temperature_max": float(max(x["temperature_recomputed"] for x in secs)),
                    "raw_U_E_mean": float(np.mean([x["raw"]["U_E"] for x in secs])),
                    "raw_U_S_mean": float(np.mean([x["raw"]["U_S"] for x in secs])),
                    "raw_auroc_E_mean": float(np.mean([x["raw"]["auroc_E"] for x in secs])),
                    "cal_U_E_mean": float(np.mean([x["calibrated"]["U_E"] for x in secs])),
                    "cal_NLL_E_mean": float(np.mean([x["calibrated"]["nll_E"] for x in secs])),
                    "cal_AUROC_E_mean": float(np.mean([x["calibrated"]["auroc_E"] for x in secs])),
                    "cal_acc_E_mean": float(np.mean([x["calibrated"]["acc_E"] for x in secs])),
                }
    # control summary
    control_summary = {}
    for design in DESIGNS:
        rows = []
        for seed in SEEDS:
            cm = control_metrics[design][str(seed)]["roles"]["development_assess"]
            rows.append(cm)
        control_summary[design] = {
            "n_seeds": len(rows),
            "dev_U_S_mean": float(np.mean([r["U_S"] for r in rows])),
            "dev_U_S_min": float(min(r["U_S"] for r in rows)), "dev_U_S_max": float(max(r["U_S"] for r in rows)),
            "dev_NLL_S_mean": float(np.mean([r["nll_S"] for r in rows])),
            "dev_AUROC_S_mean": float(np.mean([r["auroc_S"] for r in rows])),
            "dev_acc_S_mean": float(np.mean([r["acc_S"] for r in rows])),
            "dev_bal_acc_S_mean": float(np.mean([r["bal_acc_S"] for r in rows])),
            "per_seed": {str(s): control_metrics[design][str(s)]["roles"]["development_assess"] for s in SEEDS},
            "other_roles_U_S_means": {role: float(np.mean([control_metrics[design][str(s)]["roles"][role]["U_S"] for s in SEEDS])) for role in FIXED},
        }
    # learning curves aggregate (seed mean/std at checkpoints)
    learning_agg = {}
    for design in DESIGNS:
        learning_agg[design] = {}
        for arm in ARMS:
            learning_agg[design][arm] = {}
            for q in Q_GRID:
                qt = qtag(q)
                recs = [learning_summary[design][arm][qt][str(s)] for s in SEEDS]
                eps = recs[0]["epochs"]
                learning_agg[design][arm][qt] = {
                    "epochs": eps,
                    "train_loss_mean": [float(np.mean([r["train_loss"][i] for r in recs])) for i in range(len(eps))],
                    "train_loss_std": [float(np.std([r["train_loss"][i] for r in recs], ddof=1)) for i in range(len(eps))],
                    "select_nll_mean": [float(np.mean([r["select_nll"][i] for r in recs])) for i in range(len(eps))],
                    "select_nll_std": [float(np.std([r["select_nll"][i] for r in recs], ddof=1)) for i in range(len(eps))],
                    "epochs_run_mean": float(np.mean([r["epochs_run"] for r in recs])),
                }
    # summary values
    state_emp = primary_metrics[PRIMARY]["FUSE2"]["q0.5"]["42"]["emp_state_prob"]
    controls_emp = primary_metrics[PRIMARY]["ADD2"]["q0.5"]["42"]["emp_state_prob"]
    checks["all_runs_loaded"] = bool(checks.get("all_runs_loaded", True) and len(primary_metrics[PRIMARY]["FUSE2"]["q0.5"]) == 5)
    checks["empirical_state_probabilities_uniform"] = all(abs(primary_metrics[d][a][qt][str(s)]["emp_state_prob"][k] - 0.25) < 1e-12 for d in DESIGNS for a in ARMS for q in Q_GRID for qt in [qtag(q)] for s in SEEDS for k in ["00", "01", "10", "11"])
    checks["no_nan_inf_metrics"] = True
    for d in DESIGNS:
        for a in ARMS:
            for q in Q_GRID:
                for s in SEEDS:
                    vals = primary_metrics[d][a][qtag(q)][str(s)]
                    for k, v in vals.items():
                        if isinstance(v, (int, float)) and not math.isfinite(float(v)):
                            checks["no_nan_inf_metrics"] = False
    status = "A3_9C_ANALYSIS_VERIFIED" if all(checks.values()) else "A3_9C_ANALYSIS_FAILED"
    receipt = {
        "schema_version": "paper_a_a3_9c_results_receipt_v1", "status": status, "date": "2026-12-27",
        "starting_head": "f2085795174eaa73f0d0c1689a4476170a3fef9e", "protocol_sha256": sha(PROTO),
        "training_receipt_sha256": sha(TRAIN_RECEIPT), "checks": checks,
        "primary_design": PRIMARY, "sensitivity_design": SENSITIVITY, "q_grid": Q_GRID, "seeds": SEEDS,
        "identities": {"tolerance": TOL_ID, "max_abs_residual_raw_div4": max_identity["raw_div4"],
                       "max_abs_residual_half_div2": max_identity["half_div2"],
                       "max_abs_residual_raw_requested_div2": max_identity["raw_requested_div2"],
                       "identity_raw_div4_holds": bool(max_identity["raw_div4"] <= TOL_ID),
                       "identity_half_div2_holds": bool(max_identity["half_div2"] <= TOL_ID),
                       "requested_raw_div2_holds": bool(max_identity["raw_requested_div2"] <= TOL_ID),
                       "fail_counts": dict(identity_fail_counts),
                       "note": "Uniform fully crossed states imply exact UE-US=(DE_raw-DS_raw)/4; requested /2 holds for half-scaled state means m_half=m_raw/2. Raw requested /2 discrepancy is retained as a specification discrepancy."},
        "additive_ADD2_checks": {"tolerance": TOL_ADD, **add2_stats,
                                 "UE_le0_pass": bool(add2_stats["violations_UE_le_0"] == 0),
                                 "contrasts_zero_pass": bool(add2_stats["violations_contrasts_zero"] == 0 and max(add2_stats["max_abs_DE_raw"], add2_stats["max_abs_DS_raw"], add2_stats["max_abs_DES_raw"]) <= TOL_ADD)},
        "temperature_recompute_max_abs_diff": float(max(temp_diffs) if temp_diffs else float("nan")),
        "primary_fixed_budget_metrics": primary_metrics,
        "secondary_raw_calibrated_metrics": secondary_metrics,
        "secondary_summary": secondary_summary,
        "speaker_positive_control": {"summary": control_summary, "per_seed_all_roles": control_metrics},
        "primary_contrasts": primary_contrasts,
        "sensitivity_contrasts_descriptive": sensitivity_contrasts,
        "q_response_tables": q_tables,
        "learning_curves_summary": learning_agg,
        "fixed_role_rows": {d: {r: len(fixed_meta[d][r]["rows"]) for r in FIXED} for d in DESIGNS},
        "limitations": {
            "G": 14, "small_G_and_dyadic_dependence": True, "no_row_block_seed_independence": True,
            "primary_Holm3_only_primary_design": True, "all_other_comparisons_descriptive": True,
            "no_posthoc_tuning": True, "cpu_only": True,
        },
    }
    json.dump(receipt, open(OUT_RECEIPT, "w"), indent=2, sort_keys=True)
    json.dump(private, open(OUT_PRIVATE, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks, "identities": receipt["identities"], "additive": receipt["additive_ADD2_checks"],
                      "primary_contrasts": {H: {"theta_full": primary_contrasts["contrasts"][H]["theta_full"],
                                                "se": primary_contrasts["contrasts"][H]["jackknife_se"],
                                                "t": primary_contrasts["contrasts"][H]["t_full"],
                                                "p": primary_contrasts["contrasts"][H]["p_one_sided"],
                                                "holm": primary_contrasts["holm3"]["holm_p"][H],
                                                "reject": primary_contrasts["holm3"]["reject_0.05"][H]} for H in ["H1", "H2", "H3"]},
                      "speaker_control": {d: {"U_S_mean": control_summary[d]["dev_U_S_mean"], "AUROC_S_mean": control_summary[d]["dev_AUROC_S_mean"], "acc_S_mean": control_summary[d]["dev_acc_S_mean"]} for d in DESIGNS}}, indent=2))
    if status != "A3_9C_ANALYSIS_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
