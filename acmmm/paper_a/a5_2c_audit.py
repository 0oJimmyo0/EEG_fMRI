"""A5-2C — GQA transfer-localization and wording-robustness audit (CPU-only, EXPLORATORY).

Reuses existing A5-1C2 u0, A5-2A REPLAY128 {u80,u160}, and A5-2B 450 {u80,u160} checkpoints.
Zero training, downloads, feature extraction, new splits, or sealed access.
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
A52A = os.path.join(DATA, "paper_a-a5_2a")
A52B = os.path.join(DATA, "paper_a-a5_2b")
OUT_PRIV = os.path.join(DATA, "paper_a-a5_2c")

SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = ["TB_R4_d0", "TB_R4_d1", "TB_R4_d2"]
UPDATES = [80, 160]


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


def np_ln(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    m = x.mean(axis=-1, keepdims=True)
    v = x.var(axis=-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def np_fwd_mul(sd: dict, V: np.ndarray, Q: np.ndarray) -> np.ndarray:
    def g(k: str) -> np.ndarray:
        return sd[k].cpu().numpy().astype(np.float64)
    hv = np_gelu(np_ln(V @ g("pv.weight").T + g("pv.bias"), g("lnv.weight"), g("lnv.bias")))
    hq = np_gelu(np_ln(Q @ g("pq.weight").T + g("pq.bias"), g("lnq.weight"), g("lnq.bias")))
    z = np.concatenate([hv, hq, hv * hq], axis=-1)
    return z @ g("cls.weight").T + g("cls.bias")


def pair_eval_2x2(st: dict, V_all: np.ndarray, Q_all: np.ndarray,
                  arrs: dict, yes_idx: int, no_idx: int) -> dict:
    vy, qyi, vn, qni = arrs["vy"], arrs["qyi"], arrs["vn"], arrs["qni"]
    L11 = np_fwd_mul(st, V_all[vy], Q_all[qyi])
    L22 = np_fwd_mul(st, V_all[vn], Q_all[qni])
    L12 = np_fwd_mul(st, V_all[vy], Q_all[qni])
    L21 = np_fwd_mul(st, V_all[vn], Q_all[qyi])
    d11 = L11[:, yes_idx] - L11[:, no_idx]
    d22 = L22[:, yes_idx] - L22[:, no_idx]
    d12 = L12[:, yes_idx] - L12[:, no_idx]
    d21 = L21[:, yes_idx] - L21[:, no_idx]
    p1 = L11.argmax(axis=-1)
    p2 = L22.argmax(axis=-1)
    sw1 = L12.argmax(axis=-1)
    sw2 = L21.argmax(axis=-1)
    mast = (p1 == yes_idx) & (p2 == no_idx)
    yn = (d11 >= 0.0) & (d22 < 0.0)
    comp = (~mast) & yn
    swap_mast = (sw1 == yes_idx) & (sw2 == no_idx)
    swap_yn = (d12 >= 0.0) & (d21 < 0.0)
    return {
        "mast": mast, "yn": yn, "comp": comp,
        "swap_mast": swap_mast, "swap_yn": swap_yn,
        "V": (d11 + d12 - d21 - d22) / 4.0,
        "Q": (d11 + d21 - d12 - d22) / 4.0,
        "I": (d11 - d12 - d21 + d22) / 4.0,
        "R": (d11 - d22) / 2.0,
    }


def summarize_5seeds(diffs: list[float]) -> dict:
    a = np.array(diffs, dtype=np.float64)
    return {
        "seed_diffs": {str(sd): round(float(x), 6) for sd, x in zip(SEEDS, diffs)},
        "mean": round(float(np.mean(a)), 6),
        "sd": round(float(np.std(a, ddof=1)), 6),
        "min": round(float(np.min(a)), 6),
        "max": round(float(np.max(a)), 6),
        "pos_neg_tie": [int(np.sum(a > 1e-12)), int(np.sum(a < -1e-12)), int(np.sum(np.abs(a) <= 1e-12))],
    }


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_PRIV, exist_ok=True)
    os.makedirs(R_DIR, exist_ok=True)

    vocab = json.load(open(os.path.join(A51C2, "gqa_controlled_vocab_private.json")))
    v2i = {w: i for i, w in enumerate(vocab)}
    yes_idx, no_idx = v2i["yes"], v2i["no"]

    img_idx = {str(x): i for i, x in enumerate(json.load(open(os.path.join(A51C1, "gqa_clip_image_ids_private.json"))))}
    q_idx = {s: i for i, s in enumerate(json.load(open(os.path.join(A51C1, "gqa_clip_norm_questions_index_private.json"))))}
    V_all = np.load(os.path.join(A51C1, "gqa_clip_vitb16_images_fp16_private.npy")).astype(np.float64)
    Q_all = np.load(os.path.join(A51C1, "gqa_clip_vitb16_q_embs_fp16_private.npy")).astype(np.float64)

    raw_q = json.load(open(TR_Q))
    probes = json.load(open(os.path.join(A51C1, "a5_1c1_balanced_probes_private.json")))
    designs = json.load(open(A51B_DES))["designs"]
    b2b = json.load(open(os.path.join(A52B, "a5_2b_manifests_and_schedules_private.json")))
    cond_arms = b2b["cond_arms"]

    def orient_arrs(plist, q1i=0, q2i=2, ci=4, pi=5):
        vy, qyi, vn, qni, comps, preds, pks = [], [], [], [], [], [], []
        for r in plist:
            q1, q2 = r[q1i], r[q2i]
            qy, qn = (q1, q2) if norm_ans(raw_q[q1]["answer"]) == "yes" else (q2, q1)
            vy.append(img_idx[str(raw_q[qy]["imageId"])])
            qyi.append(q_idx[norm_q(raw_q[qy]["question"])])
            vn.append(img_idx[str(raw_q[qn]["imageId"])])
            qni.append(q_idx[norm_q(raw_q[qn]["question"])])
            comps.append(r[ci]); preds.append(r[pi])
            pks.append((min(q1, q2), max(q1, q2)))
        return {
            "vy": np.array(vy), "qyi": np.array(qyi), "vn": np.array(vn), "qni": np.array(qni),
            "comps": comps, "preds": preds, "pks": pks, "n": len(vy),
        }

    uc_a = orient_arrs(probes["uc_bal"], 0, 2, 4, 5)
    wp_a = orient_arrs(probes["wp_bal"], 0, 2, 4, 6)

    # Pre-build draw bank (256 pairs) and UI bank arrays
    draw_bank = {}
    draw_ui = {}
    k4_role_map = {}  # dk -> pk -> {direct, same_comp_unsel, comp_absent: [..]}
    for dk in DRAWS:
        dd = b2b["draws"][dk]
        arms = dd["arms"]
        all256 = arms["K8_N256_all"]
        draw_bank[dk] = orient_arrs(all256, 0, 1, 2, 3)
        ui_rows = [r for c, pl in sorted(designs[dk]["ui_bank_per_comp"].items()) for r in pl]
        draw_ui[dk] = orient_arrs(ui_rows, 0, 2, 4, 5)

        # Build exact K4_N64 [1 direct, 1 same_comp_unsel, 2 comp_absent] per pair
        k4_list = cond_arms["K4_N64"]
        pk_to_arm = {}
        arm_comps = {}
        for an in k4_list:
            arm_comps[an] = set(dd["arm_comps"][an])
            for r in arms[an]:
                pk_to_arm[(min(r[0], r[1]), max(r[0], r[1]))] = an
        rm = {}
        for r in all256:
            pk = (min(r[0], r[1]), max(r[0], r[1]))
            comp = r[2]
            d_arm = pk_to_arm[pk]
            scu = [an for an in k4_list if an != d_arm and comp in arm_comps[an]]
            abs_a = [an for an in k4_list if comp not in arm_comps[an]]
            assert len(scu) == 1 and len(abs_a) == 2, f"K4 role fail: {dk} {pk} {scu} {abs_a}"
            rm[pk] = {"direct": d_arm, "same_comp_unsel": scu[0], "comp_absent": abs_a,
                      "group": "G01" if "g01" in d_arm else "G23"}
        k4_role_map[dk] = rm

    k4_rows = []
    cond_bank_rows = []
    ui_rows_out = []
    probe_rows = []
    pred_het_rows = []

    for sd in SEEDS:
        st0 = torch.load(os.path.join(A51C2, "checkpoints", f"CONTROLLED__MUL__s{sd}__e10.pt"),
                         map_location="cpu", weights_only=True)
        u0_uc = pair_eval_2x2(st0, V_all, Q_all, uc_a, yes_idx, no_idx)
        u0_wp = pair_eval_2x2(st0, V_all, Q_all, wp_a, yes_idx, no_idx)
        u0_bank = {dk: pair_eval_2x2(st0, V_all, Q_all, draw_bank[dk], yes_idx, no_idx) for dk in DRAWS}
        u0_ui = {dk: pair_eval_2x2(st0, V_all, Q_all, draw_ui[dk], yes_idx, no_idx) for dk in DRAWS}

        for u in UPDATES:
            st_rp = torch.load(os.path.join(A52A, "checkpoints", f"REPLAY128__s{sd}__u{u}.pt"),
                               map_location="cpu", weights_only=True)
            rp_uc = pair_eval_2x2(st_rp, V_all, Q_all, uc_a, yes_idx, no_idx)
            rp_wp = pair_eval_2x2(st_rp, V_all, Q_all, wp_a, yes_idx, no_idx)
            rp_bank = {dk: pair_eval_2x2(st_rp, V_all, Q_all, draw_bank[dk], yes_idx, no_idx) for dk in DRAWS}
            rp_ui = {dk: pair_eval_2x2(st_rp, V_all, Q_all, draw_ui[dk], yes_idx, no_idx) for dk in DRAWS}

            # Record REPLAY128 on UC_bal/WP_bal
            for sname, ev, ev0, arr in [("UC_bal", rp_uc, u0_uc, uc_a), ("WP_bal", rp_wp, u0_wp, wp_a)]:
                m = ev["mast"]; m0 = ev0["mast"]
                probe_rows.append({
                    "seed": sd, "draw": "SHARED", "cond": "REPLAY128", "arm": "REPLAY128", "update": u, "set": sname,
                    "strict_pair_acc": float(np.mean(m)), "swap_strict_pair_acc": float(np.mean(ev["swap_mast"])),
                    "yn_pair_acc": float(np.mean(ev["yn"])), "swap_yn_pair_acc": float(np.mean(ev["swap_yn"])),
                    "repaired": int(np.sum((~m0) & m)), "regressed": int(np.sum(m0 & (~m))),
                    "competitor": int(np.sum(ev["comp"])),
                    "V_mean": float(np.mean(ev["V"])), "Q_mean": float(np.mean(ev["Q"])), "I_mean": float(np.mean(ev["I"])),
                })

            for dk in DRAWS:
                b_arr = draw_bank[dk]
                b_pks = b_arr["pks"]
                b_m0 = u0_bank[dk]["mast"]
                b_rp = rp_bank[dk]["mast"]
                u_arr = draw_ui[dk]
                u_rp = rp_ui[dk]["mast"]
                dd = b2b["draws"][dk]

                # Evaluate all 15 A5-2B arms for this (seed, draw, u)
                arm_bank_res = {}
                for cond, an_list in cond_arms.items():
                    for an in an_list:
                        st = torch.load(os.path.join(A52B, "checkpoints", f"{dk}__s{sd}__{an}__u{u}.pt"),
                                        map_location="cpu", weights_only=True)
                        ev_b = pair_eval_2x2(st, V_all, Q_all, b_arr, yes_idx, no_idx)
                        arm_bank_res[an] = ev_b["mast"]

                        # UC_bal / WP_bal
                        for sname, arr, ev0 in [("UC_bal", uc_a, u0_uc), ("WP_bal", wp_a, u0_wp)]:
                            ev = pair_eval_2x2(st, V_all, Q_all, arr, yes_idx, no_idx)
                            m = ev["mast"]; m0 = ev0["mast"]
                            probe_rows.append({
                                "seed": sd, "draw": dk, "cond": cond, "arm": an, "update": u, "set": sname,
                                "strict_pair_acc": float(np.mean(m)), "swap_strict_pair_acc": float(np.mean(ev["swap_mast"])),
                                "yn_pair_acc": float(np.mean(ev["yn"])), "swap_yn_pair_acc": float(np.mean(ev["swap_yn"])),
                                "repaired": int(np.sum((~m0) & m)), "regressed": int(np.sum(m0 & (~m))),
                                "competitor": int(np.sum(ev["comp"])),
                                "V_mean": float(np.mean(ev["V"])), "Q_mean": float(np.mean(ev["Q"])), "I_mean": float(np.mean(ev["I"])),
                            })
                            # Per-predicate heterogeneity
                            by_p = collections.defaultdict(list)
                            for i, pr in enumerate(arr["preds"]):
                                by_p[pr].append(float(m[i]))
                            for pr, vals in sorted(by_p.items()):
                                pred_het_rows.append({
                                    "seed": sd, "draw": dk, "cond": cond, "arm": an, "update": u, "set": sname,
                                    "pred": pr, "n_pairs": len(vals), "strict_pair_acc": float(np.mean(vals)),
                                })

                        # Fixed UI bank (exposed vs unexposed macro with matched REPLAY128 delta)
                        ev_u = pair_eval_2x2(st, V_all, Q_all, u_arr, yes_idx, no_idx)
                        exp_c = set(dd["arm_comps"][an])
                        by_ce, by_cu, by_ce_rp, by_cu_rp = (collections.defaultdict(list) for _ in range(4))
                        for i, c in enumerate(u_arr["comps"]):
                            if c in exp_c:
                                by_ce[c].append(float(ev_u["mast"][i])); by_ce_rp[c].append(float(u_rp[i]))
                            else:
                                by_cu[c].append(float(ev_u["mast"][i])); by_cu_rp[c].append(float(u_rp[i]))
                        ui_rows_out.append({
                            "seed": sd, "draw": dk, "cond": cond, "arm": an, "update": u,
                            "n_exp_comps": len(by_ce),
                            "exp_macro": float(np.mean([np.mean(v) for v in by_ce.values()])) if by_ce else float("nan"),
                            "exp_minus_replay": float(np.mean([np.mean(by_ce[c]) - np.mean(by_ce_rp[c]) for c in by_ce])) if by_ce else float("nan"),
                            "n_unexp_comps": len(by_cu),
                            "unexp_macro": float(np.mean([np.mean(v) for v in by_cu.values()])) if by_cu else float("nan"),
                            "unexp_minus_replay": float(np.mean([np.mean(by_cu[c]) - np.mean(by_cu_rp[c]) for c in by_cu])) if by_cu else float("nan"),
                        })

                # Task 1 — Exact K4_N64 within-target transfer on all 256 pairs
                rm = k4_role_map[dk]
                for bstate, mask_fn in [("INIT_FAIL", lambda x: not x), ("INIT_MAST", lambda x: x)]:
                    for grp_f in ["ALL", "G01", "G23"]:
                        dir_v, scu_v, abs_v, rp_v = [], [], [], []
                        for i, pk in enumerate(b_pks):
                            if not mask_fn(bool(b_m0[i])):
                                continue
                            info = rm[pk]
                            if grp_f != "ALL" and info["group"] != grp_f:
                                continue
                            dir_v.append(float(arm_bank_res[info["direct"]][i]))
                            scu_v.append(float(arm_bank_res[info["same_comp_unsel"]][i]))
                            abs_v.append(0.5 * (float(arm_bank_res[info["comp_absent"][0]][i]) + float(arm_bank_res[info["comp_absent"][1]][i])))
                            rp_v.append(float(b_rp[i]))
                        dm, sm, am, rpm = np.mean(dir_v), np.mean(scu_v), np.mean(abs_v), np.mean(rp_v)
                        k4_rows.append({
                            "seed": sd, "draw": dk, "update": u, "baseline_state": bstate, "group": grp_f,
                            "n_pairs": len(dir_v),
                            "direct": round(float(dm), 6),
                            "same_comp_unsel": round(float(sm), 6),
                            "comp_absent": round(float(am), 6),
                            "replay128": round(float(rpm), 6),
                            "scu_minus_absent": round(float(sm - am), 6),
                            "scu_minus_replay": round(float(sm - rpm), 6),
                            "absent_minus_replay": round(float(am - rpm), 6),
                        })

                # Task 2 — Exposure diagnostics for K2_N64, K8_N64, K8_N128, K8_N256 on 256-pair bank
                for cond, an_list in cond_arms.items():
                    if cond == "K4_N64":
                        continue
                    pk_to_dir = {}
                    arm_c = {an: set(dd["arm_comps"][an]) for an in an_list}
                    for an in an_list:
                        for r in dd["arms"][an]:
                            pk_to_dir[(min(r[0], r[1]), max(r[0], r[1]))] = an
                    for bstate, mask_fn in [("INIT_FAIL", lambda x: not x), ("INIT_MAST", lambda x: x)]:
                        dir_v, scu_v, abs_v, rp_v = [], [], [], []
                        for i, pk in enumerate(b_pks):
                            if not mask_fn(bool(b_m0[i])):
                                continue
                            d_an = pk_to_dir[pk]
                            comp = b_arr["comps"][i]
                            dir_v.append(float(arm_bank_res[d_an][i]))
                            scu_l = [float(arm_bank_res[an][i]) for an in an_list if an != d_an and comp in arm_c[an]]
                            abs_l = [float(arm_bank_res[an][i]) for an in an_list if comp not in arm_c[an]]
                            scu_v.append(float(np.mean(scu_l)) if scu_l else float("nan"))
                            abs_v.append(float(np.mean(abs_l)) if abs_l else float("nan"))
                            rp_v.append(float(b_rp[i]))
                        cond_bank_rows.append({
                            "seed": sd, "draw": dk, "update": u, "cond": cond, "baseline_state": bstate,
                            "n_pairs": len(dir_v),
                            "direct": round(float(np.mean(dir_v)), 6),
                            "same_comp_unsel": round(float(np.nanmean(scu_v)), 6) if not np.all(np.isnan(scu_v)) else "",
                            "comp_absent": round(float(np.nanmean(abs_v)), 6) if not np.all(np.isnan(abs_v)) else "",
                            "replay128": round(float(np.mean(rp_v)), 6),
                        })

        print(f"DONE s{sd}", flush=True)

    def wcsv(path, rows):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    p_k4 = os.path.join(P, "A5_2C_K4_WITHIN_TARGET.csv")
    p_cb = os.path.join(P, "A5_2C_OTHER_COND_BANK.csv")
    p_ui = os.path.join(P, "A5_2C_UI_EXPOSURE_DELTA.csv")
    p_pr = os.path.join(P, "A5_2C_PROBE_WORDING_DECOMP.csv")
    p_ph = os.path.join(P, "A5_2C_PREDICATE_HETEROGENEITY.csv")
    wcsv(p_k4, k4_rows); wcsv(p_cb, cond_bank_rows); wcsv(p_ui, ui_rows_out)
    wcsv(p_pr, probe_rows); wcsv(p_ph, pred_het_rows)

    # Seed-level summaries for Task 1 (avg draws within seed)
    def k4_seed_summary(u, bstate, grp, col):
        return summarize_5seeds([float(np.mean([r[col] for r in k4_rows if r["seed"] == sd and r["update"] == u and r["baseline_state"] == bstate and r["group"] == grp])) for sd in SEEDS])

    # Seed-level summaries for Task 3 C1/C2 wording & scoring robustness
    def c_wording(ca, cb, u, sname, metric):
        diffs = []
        for sd in SEEDS:
            da = np.mean([np.mean([r[metric] for r in probe_rows if r["seed"] == sd and r["draw"] == dk and r["cond"] == ca and r["update"] == u and r["set"] == sname]) for dk in DRAWS])
            db = np.mean([np.mean([r[metric] for r in probe_rows if r["seed"] == sd and r["draw"] == dk and r["cond"] == cb and r["update"] == u and r["set"] == sname]) for dk in DRAWS])
            diffs.append(float(da - db))
        return summarize_5seeds(diffs)

    receipt = {
        "schema_version": "paper_a_a5_2c_audit_receipt_v1",
        "stage": "A5-2C",
        "date": "2027-01-01",
        "status": "A5_2C_AUDIT_COMPLETE",
        "exploratory": True,
        "generated_by": "acmmm/paper_a/a5_2c_audit.py",
        "script_sha256": sha256_file(__file__),
        "k4_within_target_summaries": {
            "u80_INIT_FAIL_ALL_scu_minus_absent": k4_seed_summary(80, "INIT_FAIL", "ALL", "scu_minus_absent"),
            "u160_INIT_FAIL_ALL_scu_minus_absent": k4_seed_summary(160, "INIT_FAIL", "ALL", "scu_minus_absent"),
            "u80_INIT_FAIL_G01_scu_minus_absent": k4_seed_summary(80, "INIT_FAIL", "G01", "scu_minus_absent"),
            "u80_INIT_FAIL_G23_scu_minus_absent": k4_seed_summary(80, "INIT_FAIL", "G23", "scu_minus_absent"),
            "u80_INIT_FAIL_ALL_scu_minus_replay": k4_seed_summary(80, "INIT_FAIL", "ALL", "scu_minus_replay"),
            "u80_INIT_FAIL_ALL_absent_minus_replay": k4_seed_summary(80, "INIT_FAIL", "ALL", "absent_minus_replay"),
            "u80_INIT_MAST_ALL_scu_minus_absent": k4_seed_summary(80, "INIT_MAST", "ALL", "scu_minus_absent"),
            "u160_INIT_MAST_ALL_scu_minus_absent": k4_seed_summary(160, "INIT_MAST", "ALL", "scu_minus_absent"),
        },
        "wording_contrasts_u80": {
            "C1_UC_orig_full": c_wording("K8_N64", "K2_N64", 80, "UC_bal", "strict_pair_acc"),
            "C1_UC_swap_full": c_wording("K8_N64", "K2_N64", 80, "UC_bal", "swap_strict_pair_acc"),
            "C1_WP_orig_full": c_wording("K8_N64", "K2_N64", 80, "WP_bal", "strict_pair_acc"),
            "C1_WP_orig_yn": c_wording("K8_N64", "K2_N64", 80, "WP_bal", "yn_pair_acc"),
            "C1_WP_swap_full": c_wording("K8_N64", "K2_N64", 80, "WP_bal", "swap_strict_pair_acc"),
            "C2_UC_orig_full": c_wording("K8_N256", "K8_N64", 80, "UC_bal", "strict_pair_acc"),
            "C2_UC_swap_full": c_wording("K8_N256", "K8_N64", 80, "UC_bal", "swap_strict_pair_acc"),
            "C2_WP_orig_full": c_wording("K8_N256", "K8_N64", 80, "WP_bal", "strict_pair_acc"),
            "C2_WP_orig_yn": c_wording("K8_N256", "K8_N64", 80, "WP_bal", "yn_pair_acc"),
            "C2_WP_swap_full": c_wording("K8_N256", "K8_N64", 80, "WP_bal", "swap_strict_pair_acc"),
        },
        "wording_contrasts_u160": {
            "C2_UC_orig_full": c_wording("K8_N256", "K8_N64", 160, "UC_bal", "strict_pair_acc"),
            "C2_UC_swap_full": c_wording("K8_N256", "K8_N64", 160, "UC_bal", "swap_strict_pair_acc"),
            "C2_UC_V": c_wording("K8_N256", "K8_N64", 160, "UC_bal", "V_mean"),
            "C2_UC_Q": c_wording("K8_N256", "K8_N64", 160, "UC_bal", "Q_mean"),
            "C2_UC_I": c_wording("K8_N256", "K8_N64", 160, "UC_bal", "I_mean"),
        },
        "csv_shas": {"k4": sha256_file(p_k4), "cond_bank": sha256_file(p_cb),
                     "ui": sha256_file(p_ui), "probe": sha256_file(p_pr), "pred_het": sha256_file(p_ph)},
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(R_DIR, "A5_2C_AUDIT_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"DONE A5-2C AUDIT: K4 u80 fail scu-abs={receipt['k4_within_target_summaries']['u80_INIT_FAIL_ALL_scu_minus_absent']['mean']:+.5f}, "
          f"elapsed={receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
