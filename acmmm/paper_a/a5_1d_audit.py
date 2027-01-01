"""A5-1D — GQA failure decomposition, 2x2 interaction counterfactuals, and failure-conditioned feasibility.

CPU-only. Reuses all 40 A5-1C2 epoch-10 checkpoints, frozen CLIP caches, A5-1B banks, and A5-1C1 balanced probes.
No training, downloads, feature extraction, or sealed access.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import re
import time
from math import erf, sqrt

import numpy as np
import torch

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R_DIR = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
TR_Q = os.path.join(DATA, "paper_a-a5_0b", "train_only", "train_balanced_questions.json")
A51B_DES = os.path.join(DATA, "paper_a-a5_1b", "a5_1b_designs_private.json")
A51C1 = os.path.join(DATA, "paper_a-a5_1c1")
A51C2 = os.path.join(DATA, "paper_a-a5_1c2")
CKPT_DIR = os.path.join(A51C2, "checkpoints")
OUT_PRIV = os.path.join(DATA, "paper_a-a5_1d")

SEEDS = [42, 1027, 3407, 67, 666]
HEADS = ["QONLY", "IONLY", "ADD", "MUL"]
BACKGROUNDS = ["CONTROLLED", "NATURAL"]
FP64_TIE_TOL = 1e-6


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower().rstrip("?.!")).strip()


def norm_ans(a: str) -> str:
    return a.strip().lower()


def np_gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.vectorize(erf)(x / sqrt(2.0)))


def np_layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    m = x.mean(axis=-1, keepdims=True)
    v = x.var(axis=-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def np_forward_fp64(sd: dict, mode: str, V: np.ndarray, Q: np.ndarray) -> np.ndarray:
    def g(k: str) -> np.ndarray:
        return sd[k].cpu().numpy().astype(np.float64)
    hv = np_gelu(np_layernorm(V @ g("pv.weight").T + g("pv.bias"), g("lnv.weight"), g("lnv.bias")))
    hq = np_gelu(np_layernorm(Q @ g("pq.weight").T + g("pq.bias"), g("lnq.weight"), g("lnq.bias")))
    if mode == "QONLY":
        z = hq
    elif mode == "IONLY":
        z = hv
    elif mode == "ADD":
        z = np.concatenate([hv, hq], axis=-1)
    elif mode == "MUL":
        z = np.concatenate([hv, hq, hv * hq], axis=-1)
    else:
        raise ValueError(mode)
    return z @ g("cls.weight").T + g("cls.bias")


def logsumexp_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis)


def ce_per_example(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    lse = logsumexp_np(logits, axis=-1)
    return lse - logits[np.arange(len(y)), y]


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_PRIV, exist_ok=True)
    os.makedirs(R_DIR, exist_ok=True)

    vocab = json.load(open(os.path.join(A51C2, "gqa_controlled_vocab_private.json")))
    v2i = {w: i for i, w in enumerate(vocab)}
    yes_idx, no_idx = v2i["yes"], v2i["no"]

    img_ids = json.load(open(os.path.join(A51C1, "gqa_clip_image_ids_private.json")))
    img_idx = {str(x): i for i, x in enumerate(img_ids)}
    q_list = json.load(open(os.path.join(A51C1, "gqa_clip_norm_questions_index_private.json")))
    q_idx = {s: i for i, s in enumerate(q_list)}
    V_all = np.load(os.path.join(A51C1, "gqa_clip_vitb16_images_fp16_private.npy")).astype(np.float64)
    Q_all = np.load(os.path.join(A51C1, "gqa_clip_vitb16_q_embs_fp16_private.npy")).astype(np.float64)

    raw_q = json.load(open(TR_Q))
    probes = json.load(open(os.path.join(A51C1, "a5_1c1_balanced_probes_private.json")))
    designs = json.load(open(A51B_DES))["designs"]
    draw_keys = sorted(designs.keys())

    def orient_pair_rows(plist, group_idx: int):
        """Orient each pair so endpoint 1 is ALWAYS yes and endpoint 2 is ALWAYS no."""
        out = []
        for r in plist:
            q1, i1, q2, i2 = r[0], r[1], r[2], r[3]
            a1 = norm_ans(raw_q[q1]["answer"])
            a2 = norm_ans(raw_q[q2]["answer"])
            assert {a1, a2} == {"yes", "no"}
            if a1 == "yes":
                qy, iy, qn, in_ = q1, i1, q2, i2
            else:
                qy, iy, qn, in_ = q2, i2, q1, i1
            out.append({
                "qy": qy, "iy": iy, "qn": qn, "in": in_,
                "vy": img_idx[str(raw_q[qy]["imageId"])],
                "qyi": q_idx[norm_q(raw_q[qy]["question"])],
                "vn": img_idx[str(raw_q[qn]["imageId"])],
                "qni": q_idx[norm_q(raw_q[qn]["question"])],
                "comp": r[4], "pred": r[group_idx],
            })
        return out

    sets_info = {
        "UC_bal": orient_pair_rows(probes["uc_bal"], 5),
        "WP_bal": orient_pair_rows(probes["wp_bal"], 6),
    }
    for dk in draw_keys:
        dd = designs[dk]
        ui_rows = [r for comp, pl in sorted(dd["ui_bank_per_comp"].items()) for r in pl]
        fit_rows = [r for comp, pl in sorted(dd["control_K8_N256"].items()) for r in pl]
        sets_info[f"UI__{dk}"] = orient_pair_rows(ui_rows, 5)
        sets_info[f"FIT__{dk}"] = orient_pair_rows(fit_rows, 5)

    # Pre-build index arrays for fast batch forward
    set_arrays = {}
    for sname, rows in sets_info.items():
        set_arrays[sname] = {
            "vy": np.array([r["vy"] for r in rows], dtype=np.int64),
            "qyi": np.array([r["qyi"] for r in rows], dtype=np.int64),
            "vn": np.array([r["vn"] for r in rows], dtype=np.int64),
            "qni": np.array([r["qni"] for r in rows], dtype=np.int64),
            "pred": [r["pred"] for r in rows],
            "comp": [r["comp"] for r in rows],
            "qy": [r["qy"] for r in rows],
            "qn": [r["qn"] for r in rows],
            "n": len(rows),
        }

    decomp_rows = []
    cf_rows = []
    comp_freq_all = collections.Counter()  # (bg, head, set, ans) -> count
    max_r_id_err = 0.0
    max_b_id_err = 0.0
    model_invariants = {"ADD_max_abs_I": 0.0, "QONLY_max_abs_V": 0.0, "QONLY_max_abs_I": 0.0,
                        "IONLY_max_abs_Q": 0.0, "IONLY_max_abs_I": 0.0}

    # For Task 3: store CONTROLLED MUL per-(seed, draw) pair diagnostics
    ctrl_mul_fit = {}  # (seed, dk) -> dict keyed by (qy, qn)
    n64_rows = []
    feas_witnesses = {}
    feas_summary_rows = []
    comp_cap_rows = []

    for bg in BACKGROUNDS:
        for head in HEADS:
            for sd in SEEDS:
                cp = os.path.join(CKPT_DIR, f"{bg}__{head}__s{sd}__e10.pt")
                state = torch.load(cp, map_location="cpu", weights_only=True)
                for sname, sa in set_arrays.items():
                    n = sa["n"]
                    # Original endpoints: (vy, qyi) and (vn, qni)
                    L11 = np_forward_fp64(state, head, V_all[sa["vy"]], Q_all[sa["qyi"]])
                    L22 = np_forward_fp64(state, head, V_all[sa["vn"]], Q_all[sa["qni"]])
                    # Crossed combinations: (vy, qni) and (vn, qyi)
                    L12 = np_forward_fp64(state, head, V_all[sa["vy"]], Q_all[sa["qni"]])
                    L21 = np_forward_fp64(state, head, V_all[sa["vn"]], Q_all[sa["qyi"]])

                    d11 = L11[:, yes_idx] - L11[:, no_idx]
                    d22 = L22[:, yes_idx] - L22[:, no_idx]
                    d12 = L12[:, yes_idx] - L12[:, no_idx]
                    d21 = L21[:, yes_idx] - L21[:, no_idx]

                    R = (d11 - d22) / 2.0
                    B = (d11 + d22) / 2.0
                    V = (d11 + d12 - d21 - d22) / 4.0
                    Q = (d11 + d21 - d12 - d22) / 4.0
                    I = (d11 - d12 - d21 + d22) / 4.0
                    GM = (d11 + d12 + d21 + d22) / 4.0

                    max_r_id_err = max(max_r_id_err, float(np.max(np.abs(R - (V + Q)))))
                    max_b_id_err = max(max_b_id_err, float(np.max(np.abs(B - (GM + I)))))
                    if head == "ADD":
                        model_invariants["ADD_max_abs_I"] = max(model_invariants["ADD_max_abs_I"], float(np.max(np.abs(I))))
                    elif head == "QONLY":
                        model_invariants["QONLY_max_abs_V"] = max(model_invariants["QONLY_max_abs_V"], float(np.max(np.abs(V))))
                        model_invariants["QONLY_max_abs_I"] = max(model_invariants["QONLY_max_abs_I"], float(np.max(np.abs(I))))
                    elif head == "IONLY":
                        model_invariants["IONLY_max_abs_Q"] = max(model_invariants["IONLY_max_abs_Q"], float(np.max(np.abs(Q))))
                        model_invariants["IONLY_max_abs_I"] = max(model_invariants["IONLY_max_abs_I"], float(np.max(np.abs(I))))

                    p1 = L11.argmax(axis=-1)
                    p2 = L22.argmax(axis=-1)
                    c1 = (p1 == yes_idx)
                    c2 = (p2 == no_idx)
                    bc1 = (d11 >= 0.0)
                    bc2 = (d22 < 0.0)

                    # Swapped-wording pair accuracy (image1 with q2 vs image2 with q1)
                    sw_c1 = (L12.argmax(axis=-1) == yes_idx)
                    sw_c2 = (L21.argmax(axis=-1) == no_idx)
                    sw_bc1 = (d12 >= 0.0)
                    sw_bc2 = (d21 < 0.0)

                    m_master = c1 & c2
                    m_comp = (~m_master) & (bc1 & bc2)
                    m_res_fail = ~(bc1 & bc2)
                    m_over = m_res_fail & (R > 0.0)
                    m_rev = m_res_fail & (R < 0.0)
                    m_neut = m_res_fail & (R == 0.0)
                    assert int(np.sum(m_master) + np.sum(m_comp) + np.sum(m_over) + np.sum(m_rev) + np.sum(m_neut)) == n

                    for i in np.where(m_comp)[0]:
                        if p1[i] != yes_idx:
                            comp_freq_all[(bg, head, sname, vocab[int(p1[i])])] += 1
                        if p2[i] != no_idx:
                            comp_freq_all[(bg, head, sname, vocab[int(p2[i])])] += 1

                    ce1 = ce_per_example(L11, np.full(n, yes_idx, dtype=np.int64))
                    ce2 = ce_per_example(L22, np.full(n, no_idx, dtype=np.int64))

                    decomp_rows.append({
                        "bg": bg, "head": head, "seed": sd, "set": sname, "n_pairs": n,
                        "mastered": int(np.sum(m_master)),
                        "competitor": int(np.sum(m_comp)),
                        "override": int(np.sum(m_over)),
                        "reverse": int(np.sum(m_rev)),
                        "neutral": int(np.sum(m_neut)),
                        "strict_pair_acc": round(float(np.mean(m_master)), 6),
                        "yn_pair_acc": round(float(np.mean(bc1 & bc2)), 6),
                        "full_res_gap": round(float(np.mean(bc1 & bc2) - np.mean(m_master)), 6),
                        "R_mean": round(float(np.mean(R)), 6),
                        "B_mean": round(float(np.mean(B)), 6),
                        "abs_B_mean": round(float(np.mean(np.abs(B))), 6),
                        "d1_mean": round(float(np.mean(d11)), 6),
                        "d2_mean": round(float(np.mean(d22)), 6),
                        "ce_mean": round(float(np.mean(0.5 * (ce1 + ce2))), 6),
                        "n_ties_R": int(np.sum(R == 0.0)),
                    })
                    cf_rows.append({
                        "bg": bg, "head": head, "seed": sd, "set": sname, "n_pairs": n,
                        "V_mean": round(float(np.mean(V)), 6),
                        "Q_mean": round(float(np.mean(Q)), 6),
                        "I_mean": round(float(np.mean(I)), 6),
                        "I_abs_mean": round(float(np.mean(np.abs(I))), 6),
                        "GM_mean": round(float(np.mean(GM)), 6),
                        "R_mean": round(float(np.mean(R)), 6),
                        "B_mean": round(float(np.mean(B)), 6),
                        "orig_strict_pair_acc": round(float(np.mean(m_master)), 6),
                        "swap_strict_pair_acc": round(float(np.mean(sw_c1 & sw_c2)), 6),
                        "orig_yn_pair_acc": round(float(np.mean(bc1 & bc2)), 6),
                        "swap_yn_pair_acc": round(float(np.mean(sw_bc1 & sw_bc2)), 6),
                    })

                    if bg == "CONTROLLED" and head == "MUL" and sname.startswith("FIT__"):
                        dk = sname.split("__", 1)[1]
                        pmap = {}
                        for i in range(n):
                            key = (min(sa["qy"][i], sa["qn"][i]), max(sa["qy"][i], sa["qn"][i]))
                            elig = int(not m_master[i])
                            selig = int((p1[i] == p2[i]) and (c1[i] ^ c2[i]))
                            pmap[key] = {
                                "comp": sa["comp"][i], "pred": sa["pred"][i],
                                "mastered": int(m_master[i]),
                                "partial": int(c1[i] ^ c2[i]),
                                "complete_failure": int((~c1[i]) & (~c2[i])),
                                "eligible": elig, "strict_eligible": selig,
                                "R": float(R[i]), "B": float(B[i]), "I": float(I[i]),
                                "ce": float(0.5 * (ce1[i] + ce2[i])),
                                "qy": sa["qy"][i], "qn": sa["qn"][i],
                            }
                        ctrl_mul_fit[(sd, dk)] = pmap

    # Task 3A — Failure-conditioned compact counterbalanced feasibility (CONTROLLED MUL e10)
    grid_specs = [
        ("R4_K1_N16", 4, 1, 16, 4),
        ("R4_K2_N16", 4, 2, 16, 2),
        ("R4_K4_N16", 4, 4, 16, 1),
        ("R4_K2_N32", 4, 2, 32, 4),
        ("R4_K4_N32", 4, 4, 32, 2),
        ("R4_K8_N32", 4, 8, 32, 1),
    ]
    # Check feasibility of each (K, q) AND counterbalanced comparison families:
    #   F16: K=[1,2,4], N=16 (needs 4 comps/pred with >=4 elig? Wait: for counterbalanced K1/K2/K4 over SAME 4-comp universe,
    #        every chosen comp appears in K1 (need q=4), K2 (need q=2), K4 (need q=1) => min cap >= 4!)
    #   F16_24: K=[2,4], N=16 (same 4-comp universe, min cap >= 2)
    #   F32_24: K=[2,4], N=32 (same 4-comp universe, min cap >= 4)
    #   F32_248: K=[2,4,8], N=32 (same 8-comp universe, min cap >= 4)
    families = [
        ("FAM_N16_K124", 4, 4),   # need >=4 comps/pred each with cap >=4
        ("FAM_N16_K24",  4, 2),   # need >=4 comps/pred each with cap >=2
        ("FAM_N32_K24",  4, 4),   # need >=4 comps/pred each with cap >=4
        ("FAM_N32_K248", 8, 4),   # need >=8 comps/pred each with cap >=4
    ]

    for dk in draw_keys:
        dd = designs[dk]
        preds = list(dd["selected_ps"])
        # Map comp -> list of pair keys
        comp_to_pkeys = collections.defaultdict(list)
        comp_to_pred = {}
        for comp, plist in sorted(dd["control_K8_N256"].items()):
            for r in plist:
                pk = (min(r[0], r[2]), max(r[0], r[2]))
                comp_to_pkeys[comp].append(pk)
                comp_to_pred[comp] = r[5]

        for elig_type, ekey in [("ELIGIBLE", "eligible"), ("STRICT_ELIGIBLE", "strict_eligible")]:
            for sd in SEEDS:
                pmap = ctrl_mul_fit[(sd, dk)]
                by_pred = collections.defaultdict(list)
                for comp in sorted(comp_to_pkeys.keys()):
                    pks = comp_to_pkeys[comp]
                    elig_pks = [pk for pk in pks if pmap[pk][ekey] == 1]
                    cap = len(elig_pks)
                    mean_ce = float(np.mean([pmap[pk]["ce"] for pk in pks]))
                    mean_R = float(np.mean([pmap[pk]["R"] for pk in pks]))
                    by_pred[comp_to_pred[comp]].append((comp, cap, elig_pks))
                    comp_cap_rows.append({
                        "draw": dk, "seed": sd, "elig_type": elig_type,
                        "pred": comp_to_pred[comp], "comp": comp,
                        "total_pairs": len(pks), "cap": cap,
                        "mean_ce": round(mean_ce, 6), "mean_R": round(mean_R, 6),
                    })

                for fname, need_comps, min_cap in families:
                    sel_comps = {}
                    ok = True
                    for pr_name in preds:
                        cands = [(c, cap, epks) for (c, cap, epks) in by_pred[pr_name] if cap >= min_cap]
                        if len(cands) < need_comps:
                            ok = False
                            break
                        # Deterministic selection by comp name (outcome-independent tie-break after eligibility filter)
                        sel_comps[pr_name] = sorted(cands, key=lambda x: x[0])[:need_comps]
                    feas_summary_rows.append({
                        "draw": dk, "seed": sd, "elig_type": elig_type,
                        "family": fname, "need_comps_per_pred": need_comps,
                        "min_cap_per_comp": min_cap, "feasible": int(ok),
                        "min_qual_comps_across_preds": min(
                            sum(1 for (_, cap, _) in by_pred[p] if cap >= min_cap) for p in preds
                        ),
                    })
                    if ok:
                        wkey = f"{dk}__s{sd}__{elig_type}__{fname}"
                        feas_witnesses[wkey] = {
                            p: {c: [[pk[0], pk[1]] for pk in epks[:min_cap]] for (c, _, epks) in lst}
                            for p, lst in sel_comps.items()
                        }

        # Task 3B — Audit original 7 A5-1B N64 arms for CONTROLLED MUL e10
        arm_names = sorted(dd["arms_N64"].keys())
        for sd in SEEDS:
            pmap = ctrl_mul_fit[(sd, dk)]
            for aname in arm_names:
                arm = dd["arms_N64"][aname]
                arm_pks = []
                for comp, plist in sorted(arm.items()):
                    for r in plist:
                        arm_pks.append((min(r[0], r[2]), max(r[0], r[2])))
                n_a = len(arm_pks)
                mast = sum(pmap[pk]["mastered"] for pk in arm_pks)
                part = sum(pmap[pk]["partial"] for pk in arm_pks)
                cf = sum(pmap[pk]["complete_failure"] for pk in arm_pks)
                elig = sum(pmap[pk]["eligible"] for pk in arm_pks)
                selig = sum(pmap[pk]["strict_eligible"] for pk in arm_pks)
                ces = [pmap[pk]["ce"] for pk in arm_pks]
                rs = [pmap[pk]["R"] for pk in arm_pks]
                bs = [pmap[pk]["B"] for pk in arm_pks]
                # Exposure quota per comp (K2->8, K4->4, K8->2)
                n_comps = len(arm)
                per_comp_counts = [len(pl) for pl in arm.values()]
                n64_rows.append({
                    "draw": dk, "seed": sd, "arm": aname, "n_pairs": n_a, "n_comps": n_comps,
                    "pairs_per_comp_min": min(per_comp_counts), "pairs_per_comp_max": max(per_comp_counts),
                    "mastered": mast, "partial": part, "complete_failure": cf,
                    "eligible": elig, "elig_rate": round(elig / n_a, 5),
                    "strict_eligible": selig, "strict_elig_rate": round(selig / n_a, 5),
                    "ce_mean": round(float(np.mean(ces)), 5),
                    "R_mean": round(float(np.mean(rs)), 5),
                    "B_mean": round(float(np.mean(bs)), 5),
                    "abs_B_mean": round(float(np.mean(np.abs(bs))), 5),
                })

    # Write CSVs
    def write_csv(path, rows):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    p_decomp = os.path.join(P, "A5_1D_FAILURE_DECOMPOSITION.csv")
    p_cf = os.path.join(P, "A5_1D_COUNTERFACTUAL_2X2.csv")
    p_feas = os.path.join(P, "A5_1D_FEASIBILITY_SUMMARY.csv")
    p_n64 = os.path.join(P, "A5_1D_N64_ARMS_AUDIT.csv")
    write_csv(p_decomp, decomp_rows)
    write_csv(p_cf, cf_rows)
    write_csv(p_feas, feas_summary_rows)
    write_csv(p_n64, n64_rows)

    wit_path = os.path.join(OUT_PRIV, "a5_1d_feasibility_witnesses_private.json")
    with open(wit_path, "w") as f:
        json.dump(feas_witnesses, f)

    # Top competitor answers for CONTROLLED MUL across UC_bal/WP_bal/UI/FIT
    top_comp_ans = {}
    for s_prefix in ["UC_bal", "WP_bal"]:
        sub = collections.Counter({ans: cnt for (bg, h, sn, ans), cnt in comp_freq_all.items()
                                   if bg == "CONTROLLED" and h == "MUL" and sn == s_prefix})
        top_comp_ans[f"CONTROLLED__MUL__{s_prefix}"] = sub.most_common(10)

    # Compact feasibility counts across 15 (seed x draw) instances
    fam_counts = {}
    for et in ["ELIGIBLE", "STRICT_ELIGIBLE"]:
        for fn, _, _ in families:
            sub = [r for r in feas_summary_rows if r["elig_type"] == et and r["family"] == fn]
            fam_counts[f"{et}__{fn}"] = {"feasible": sum(r["feasible"] for r in sub), "total": len(sub)}

    receipt = {
        "schema_version": "paper_a_a5_1d_audit_receipt_v1",
        "stage": "A5-1D",
        "date": "2027-01-01",
        "status": "A5_1D_AUDIT_COMPLETE",
        "generated_by": "acmmm/paper_a/a5_1d_audit.py",
        "script_sha256": sha256_file(__file__),
        "max_r_identity_err": max_r_id_err,
        "max_b_identity_err": max_b_id_err,
        "model_invariants": model_invariants,
        "n_decomp_rows": len(decomp_rows),
        "n_cf_rows": len(cf_rows),
        "n_feas_rows": len(feas_summary_rows),
        "n_n64_rows": len(n64_rows),
        "n_witnesses_saved": len(feas_witnesses),
        "family_feasibility_out_of_15": fam_counts,
        "top_competitor_answers": top_comp_ans,
        "csv_shas": {
            "decomp": sha256_file(p_decomp),
            "cf": sha256_file(p_cf),
            "feas": sha256_file(p_feas),
            "n64": sha256_file(p_n64),
        },
        "witness_private_sha256": sha256_file(wit_path),
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(R_DIR, "A5_1D_AUDIT_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"DONE A5-1D AUDIT: R_err={max_r_id_err:.2e}, B_err={max_b_id_err:.2e}, "
          f"ADD_I={model_invariants['ADD_max_abs_I']:.2e}, witnesses={len(feas_witnesses)}, "
          f"elapsed={receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
