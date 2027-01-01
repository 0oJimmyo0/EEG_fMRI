"""A5-2B Tasks 2 & 3 — GQA composition vs instance coverage (225 new runs + reused A5-2A REPLAY128).

15 arms x 3 draws x 5 seeds = 225 new runs initialized from CONTROLLED__MUL__s{seed}__e10.pt.
Fresh AdamW lr=1e-4, wd=1e-4, FP32, alpha=0.10, 128 bg Qs + 8 pairs/update, 160 updates.
Retains u80 and u160 weights (450 ckpts ~5.1 GiB) and compact predictions at u0/10/20/40/80/160.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import re
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R_DIR = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
TR_Q = os.path.join(DATA, "paper_a-a5_0b", "train_only", "train_balanced_questions.json")
A51B_DES = os.path.join(DATA, "paper_a-a5_1b", "a5_1b_designs_private.json")
A51C1 = os.path.join(DATA, "paper_a-a5_1c1")
A51C2 = os.path.join(DATA, "paper_a-a5_1c2")
A52A_MAN = os.path.join(DATA, "paper_a-a5_2a", "a5_2a_manifests_and_schedules_private.json")
OUT_PRIV = os.path.join(DATA, "paper_a-a5_2b")
CKPT_DIR = os.path.join(OUT_PRIV, "checkpoints")
PRED_DIR = os.path.join(OUT_PRIV, "predictions")

SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = ["TB_R4_d0", "TB_R4_d1", "TB_R4_d2"]
UPDATES = 160
SAVE_UPDATES = [0, 10, 20, 40, 80, 160]
RETAIN_WEIGHT_UPDATES = {80, 160}
RET_UPDATES = {0, 80, 160}
ALPHA = 0.10
LR = 1e-4
WD = 1e-4


class VQAHead(nn.Module):
    def __init__(self, mode: str, n_cls: int):
        super().__init__()
        self.mode = mode
        self.pv = nn.Linear(512, 512)
        self.lnv = nn.LayerNorm(512)
        self.pq = nn.Linear(512, 512)
        self.lnq = nn.LayerNorm(512)
        in_d = 512 if mode in ("QONLY", "IONLY") else (1024 if mode == "ADD" else 1536)
        self.cls = nn.Linear(in_d, n_cls)

    def forward(self, v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        hv = F.gelu(self.lnv(self.pv(v)))
        hq = F.gelu(self.lnq(self.pq(q)))
        if self.mode == "QONLY": z = hq
        elif self.mode == "IONLY": z = hv
        elif self.mode == "ADD": z = torch.cat([hv, hq], dim=-1)
        elif self.mode == "MUL": z = torch.cat([hv, hq, hv * hq], dim=-1)
        else: raise ValueError(self.mode)
        return self.cls(z)


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower().rstrip("?.!")).strip()


def norm_ans(a: str) -> str:
    return a.strip().lower()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(PRED_DIR, exist_ok=True)
    os.makedirs(R_DIR, exist_ok=True)

    vocab = json.load(open(os.path.join(A51C2, "gqa_controlled_vocab_private.json")))
    v2i = {w: i for i, w in enumerate(vocab)}
    n_cls = len(vocab)
    yes_idx, no_idx = v2i["yes"], v2i["no"]

    img_ids = json.load(open(os.path.join(A51C1, "gqa_clip_image_ids_private.json")))
    img_idx = {str(x): i for i, x in enumerate(img_ids)}
    q_list = json.load(open(os.path.join(A51C1, "gqa_clip_norm_questions_index_private.json")))
    q_idx = {s: i for i, s in enumerate(q_list)}
    V_t = torch.from_numpy(np.load(os.path.join(A51C1, "gqa_clip_vitb16_images_fp16_private.npy")).astype(np.float32)).to(device)
    Q_t = torch.from_numpy(np.load(os.path.join(A51C1, "gqa_clip_vitb16_q_embs_fp16_private.npy")).astype(np.float32)).to(device)

    raw_q = json.load(open(TR_Q))
    man = json.load(open(os.path.join(A51C1, "a5_1c1_role_manifests_v2_private.json")))
    probes = json.load(open(os.path.join(A51C1, "a5_1c1_balanced_probes_private.json")))
    designs = json.load(open(A51B_DES))["designs"]
    a52a = json.load(open(A52A_MAN))
    bundle = json.load(open(os.path.join(OUT_PRIV, "a5_2b_manifests_and_schedules_private.json")))
    cond_arms = bundle["cond_arms"]
    arm_to_cond = {an: c for c, lst in cond_arms.items() for an in lst}

    ctrl_qids = man["bg_CONTROLLED_v2_qids"]
    bg_vi = np.array([img_idx[str(raw_q[q]["imageId"])] for q in ctrl_qids], dtype=np.int64)
    bg_qi = np.array([q_idx[norm_q(raw_q[q]["question"])] for q in ctrl_qids], dtype=np.int64)
    bg_yi = np.array([v2i[norm_ans(raw_q[q]["answer"])] for q in ctrl_qids], dtype=np.int64)

    ret_qids = man["retention_qids"]
    ret_vi = np.array([img_idx[str(raw_q[q]["imageId"])] for q in ret_qids], dtype=np.int64)
    ret_qi = np.array([q_idx[norm_q(raw_q[q]["question"])] for q in ret_qids], dtype=np.int64)
    ret_yi = np.array([v2i.get(norm_ans(raw_q[q]["answer"]), -100) for q in ret_qids], dtype=np.int64)
    ret_yn = np.array([norm_ans(raw_q[q]["answer"]) in ("yes", "no") for q in ret_qids], dtype=bool)

    def orient_pairs(plist, q1i=0, q2i=2, ci=4, pi=5):
        vy, qyi, vn, qni, comps, preds = [], [], [], [], [], []
        for r in plist:
            q1, q2 = r[q1i], r[q2i]
            a1, a2 = norm_ans(raw_q[q1]["answer"]), norm_ans(raw_q[q2]["answer"])
            assert {a1, a2} == {"yes", "no"}
            qy, qn = (q1, q2) if a1 == "yes" else (q2, q1)
            vy.append(img_idx[str(raw_q[qy]["imageId"])])
            qyi.append(q_idx[norm_q(raw_q[qy]["question"])])
            vn.append(img_idx[str(raw_q[qn]["imageId"])])
            qni.append(q_idx[norm_q(raw_q[qn]["question"])])
            comps.append(r[ci]); preds.append(r[pi])
        return {
            "vy": np.array(vy, dtype=np.int64), "qyi": np.array(qyi, dtype=np.int64),
            "vn": np.array(vn, dtype=np.int64), "qni": np.array(qni, dtype=np.int64),
            "comps": comps, "preds": preds, "n": len(vy),
        }

    uc_d = orient_pairs(probes["uc_bal"], 0, 2, 4, 5)
    wp_d = orient_pairs(probes["wp_bal"], 0, 2, 4, 6)
    ui_d = {dk: orient_pairs([r for c, pl in sorted(designs[dk]["ui_bank_per_comp"].items()) for r in pl], 0, 2, 4, 5)
            for dk in DRAWS}

    criterion = nn.CrossEntropyLoss(reduction="mean")
    ce_sum_fn = nn.CrossEntropyLoss(reduction="sum")

    @torch.no_grad()
    def eval_pairs_2x2(model, pd, base_mask=None):
        model.eval()
        vy, qyi, vn, qni, n = pd["vy"], pd["qyi"], pd["vn"], pd["qni"], pd["n"]
        L11 = model(V_t[vy], Q_t[qyi])
        L22 = model(V_t[vn], Q_t[qni])
        L12 = model(V_t[vy], Q_t[qni])
        L21 = model(V_t[vn], Q_t[qyi])
        yt_y = torch.full((n,), yes_idx, device=device, dtype=torch.long)
        yt_n = torch.full((n,), no_idx, device=device, dtype=torch.long)
        ce = float(0.5 * (ce_sum_fn(L11, yt_y) + ce_sum_fn(L22, yt_n)).item() / n)
        d11 = (L11[:, yes_idx] - L11[:, no_idx]).cpu().numpy()
        d22 = (L22[:, yes_idx] - L22[:, no_idx]).cpu().numpy()
        d12 = (L12[:, yes_idx] - L12[:, no_idx]).cpu().numpy()
        d21 = (L21[:, yes_idx] - L21[:, no_idx]).cpu().numpy()
        V = (d11 + d12 - d21 - d22) / 4.0
        Q = (d11 + d21 - d12 - d22) / 4.0
        I = (d11 - d12 - d21 + d22) / 4.0
        p1 = L11.argmax(-1).cpu().numpy().astype(np.int32)
        p2 = L22.argmax(-1).cpu().numpy().astype(np.int32)
        sw1 = L12.argmax(-1).cpu().numpy().astype(np.int32)
        sw2 = L21.argmax(-1).cpu().numpy().astype(np.int32)
        m_mast = (p1 == yes_idx) & (p2 == no_idx)
        m_yn = (d11 >= 0) & (d22 < 0)
        out = {
            "n_pairs": n,
            "strict_pair_acc": float(np.mean(m_mast)),
            "swap_strict_pair_acc": float(np.mean((sw1 == yes_idx) & (sw2 == no_idx))),
            "yn_pair_acc": float(np.mean(m_yn)),
            "ce": ce,
            "V_mean": float(np.mean(V)), "Q_mean": float(np.mean(Q)), "I_mean": float(np.mean(I)),
        }
        if base_mask is not None:
            rep = int(np.sum((~base_mask) & m_mast))
            reg = int(np.sum(base_mask & (~m_mast)))
            out.update({"repaired": rep, "regressed": reg, "retained": int(np.sum(base_mask & m_mast)),
                        "net_gain": float((rep - reg) / n)})
        return out, p1, p2, m_mast

    @torch.no_grad()
    def eval_ret(model):
        model.eval()
        n = len(ret_yi)
        preds = np.empty(n, dtype=np.int32)
        for i in range(0, n, 4096):
            preds[i:i + 4096] = model(V_t[ret_vi[i:i + 4096]], Q_t[ret_qi[i:i + 4096]]).argmax(-1).cpu().numpy()
        corr = (preds == ret_yi)
        return {"overall_acc": float(np.mean(corr)), "yn_acc": float(np.mean(corr[ret_yn])),
                "non_yn_acc": float(np.mean(corr[~ret_yn]))}

    eval_rows = []
    ret_rows = []
    acq_rows = []
    ui_rows = []

    for sd in SEEDS:
        init_state = torch.load(os.path.join(A51C2, "checkpoints", f"CONTROLLED__MUL__s{sd}__e10.pt"),
                                map_location=device, weights_only=True)
        bg_sched = a52a["bg_sched_idx"][str(sd)]
        bm = VQAHead("MUL", n_cls).to(device); bm.load_state_dict(init_state)
        _, _, _, base_uc = eval_pairs_2x2(bm, uc_d)
        _, _, _, base_wp = eval_pairs_2x2(bm, wp_d)

        for dk in DRAWS:
            dd = bundle["draws"][dk]
            uipd = ui_d[dk]
            for an, sel_list in sorted(dd["arms"].items()):
                cond = arm_to_cond[an]
                tag = f"{dk}__s{sd}__{an}"
                sel_d = orient_pairs(sel_list, 0, 1, 2, 3)
                exp_comps = set(dd["arm_comps"][an])
                c_sched = bundle["schedules"][tag]

                # Baseline mastery mask on selected pairs
                _, _, _, sel_base = eval_pairs_2x2(bm, sel_d)
                n_fail_init = int(np.sum(~sel_base))
                n_mast_init = int(np.sum(sel_base))

                c_vi1 = np.array([img_idx[str(raw_q[r[0]]["imageId"])] for r in sel_list], dtype=np.int64)
                c_qi1 = np.array([q_idx[norm_q(raw_q[r[0]]["question"])] for r in sel_list], dtype=np.int64)
                c_y1 = np.array([v2i[norm_ans(raw_q[r[0]]["answer"])] for r in sel_list], dtype=np.int64)
                c_vi2 = np.array([img_idx[str(raw_q[r[1]]["imageId"])] for r in sel_list], dtype=np.int64)
                c_qi2 = np.array([q_idx[norm_q(raw_q[r[1]]["question"])] for r in sel_list], dtype=np.int64)
                c_y2 = np.array([v2i[norm_ans(raw_q[r[1]]["answer"])] for r in sel_list], dtype=np.int64)

                model = VQAHead("MUL", n_cls).to(device)
                model.load_state_dict(init_state)
                opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

                def record(u):
                    if u in RETAIN_WEIGHT_UPDATES:
                        torch.save(model.state_dict(), os.path.join(CKPT_DIR, f"{tag}__u{u}.pt"))
                    uc_m, ucp1, ucp2, _ = eval_pairs_2x2(model, uc_d, base_uc)
                    wp_m, wpp1, wpp2, _ = eval_pairs_2x2(model, wp_d, base_wp)
                    eval_rows.append({"tag": tag, "seed": sd, "draw": dk, "cond": cond, "arm": an, "update": u, "set": "UC_bal", **uc_m})
                    eval_rows.append({"tag": tag, "seed": sd, "draw": dk, "cond": cond, "arm": an, "update": u, "set": "WP_bal", **wp_m})
                    sm, _, _, smast = eval_pairs_2x2(model, sel_d)
                    acq_rows.append({
                        "tag": tag, "seed": sd, "draw": dk, "cond": cond, "arm": an, "update": u,
                        "n_sel": len(sel_list), "n_fail_init": n_fail_init, "n_mast_init": n_mast_init,
                        "sel_all_acc": sm["strict_pair_acc"],
                        "sel_init_fail_acc": float(np.mean(smast[~sel_base])) if n_fail_init > 0 else float("nan"),
                        "sel_init_mast_acc": float(np.mean(smast[sel_base])) if n_mast_init > 0 else float("nan"),
                    })
                    uim, _, _, uimast = eval_pairs_2x2(model, uipd)
                    by_c = collections.defaultdict(list)
                    for i, c in enumerate(uipd["comps"]):
                        by_c[c].append(float(uimast[i]))
                    ev = [float(np.mean(v)) for c, v in by_c.items() if c in exp_comps]
                    uv = [float(np.mean(v)) for c, v in by_c.items() if c not in exp_comps]
                    ui_rows.append({
                        "tag": tag, "seed": sd, "draw": dk, "cond": cond, "arm": an, "update": u,
                        "ui_all_acc": uim["strict_pair_acc"],
                        "n_exp": len(ev), "ui_exp_macro": float(np.mean(ev)) if ev else float("nan"),
                        "n_unexp": len(uv), "ui_unexp_macro": float(np.mean(uv)) if uv else float("nan"),
                    })
                    if u in RET_UPDATES:
                        rm = eval_ret(model)
                        ret_rows.append({"tag": tag, "seed": sd, "draw": dk, "cond": cond, "arm": an, "update": u, **rm})
                    np.savez_compressed(os.path.join(PRED_DIR, f"{tag}__u{u}.npz"),
                                        uc_p1=ucp1, uc_p2=ucp2, wp_p1=wpp1, wp_p2=wpp2)

                record(0)
                for u in range(1, UPDATES + 1):
                    model.train()
                    bi = np.array(bg_sched[u - 1], dtype=np.int64)
                    ci = np.array(c_sched[u - 1], dtype=np.int64)
                    cv = torch.from_numpy(np.concatenate([bg_vi[bi], c_vi1[ci], c_vi2[ci]])).to(device)
                    cq = torch.from_numpy(np.concatenate([bg_qi[bi], c_qi1[ci], c_qi2[ci]])).to(device)
                    cy = torch.from_numpy(np.concatenate([bg_yi[bi], c_y1[ci], c_y2[ci]])).to(device, dtype=torch.long)
                    opt.zero_grad(set_to_none=True)
                    lg = model(V_t[cv], Q_t[cq])
                    loss = (1.0 - ALPHA) * criterion(lg[:128], cy[:128]) + ALPHA * criterion(lg[128:], cy[128:])
                    loss.backward()
                    opt.step()
                    if u in SAVE_UPDATES:
                        record(u)
            print(f"DONE s{sd} {dk} (15 arms)", flush=True)

    # Load reused A5-2A REPLAY128
    rp_eval = [r for r in csv.DictReader(open(os.path.join(P, "A5_2A_EVAL_RESULTS.csv"))) if r["arm"] == "REPLAY128"]

    def wcsv(path, rows):
        keys = sorted({k for r in rows for k in r.keys()})
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    p_eval = os.path.join(P, "A5_2B_EVAL_RESULTS.csv")
    p_ret = os.path.join(P, "A5_2B_RETENTION_RESULTS.csv")
    p_acq = os.path.join(P, "A5_2B_ACQ_RESULTS.csv")
    p_ui = os.path.join(P, "A5_2B_UI_EXPOSURE_RESULTS.csv")
    wcsv(p_eval, eval_rows); wcsv(p_ret, ret_rows); wcsv(p_acq, acq_rows); wcsv(p_ui, ui_rows)

    def cond_seed_val(cond, sd, u, sname, metric="strict_pair_acc"):
        dd = []
        for dk in DRAWS:
            sub = [r[metric] for r in eval_rows if r["cond"] == cond and r["seed"] == sd and r["draw"] == dk and r["update"] == u and r["set"] == sname]
            dd.append(float(np.mean(sub)))
        return float(np.mean(dd))

    def contrast(ca, cb, u=80, sname="UC_bal"):
        diffs = [cond_seed_val(ca, sd, u, sname) - cond_seed_val(cb, sd, u, sname) for sd in SEEDS]
        arr = np.array(diffs)
        return {
            "seed_diffs": {str(sd): round(float(d), 6) for sd, d in zip(SEEDS, diffs)},
            "mean": round(float(np.mean(arr)), 6), "sd": round(float(np.std(arr, ddof=1)), 6),
            "min": round(float(np.min(arr)), 6), "max": round(float(np.max(arr)), 6),
            "pos_neg_tie": [int(np.sum(arr > 1e-12)), int(np.sum(arr < -1e-12)), int(np.sum(np.abs(arr) <= 1e-12))],
        }

    cond_means = {}
    for u in (80, 160):
        for sname in ("UC_bal", "WP_bal"):
            rp_m = float(np.mean([float(r["strict_pair_acc"]) for r in rp_eval if r["update"] == str(u) and r["set"] == sname]))
            d = {"REPLAY128": round(rp_m, 6)}
            for cond in cond_arms:
                d[cond] = round(float(np.mean([cond_seed_val(cond, sd, u, sname) for sd in SEEDS])), 6)
            cond_means[f"u{u}__{sname}"] = d

    receipt = {
        "schema_version": "paper_a_a5_2b_train_receipt_v1",
        "stage": "A5-2B",
        "date": "2027-01-01",
        "status": "A5_2B_TRAIN_EVAL_COMPLETE",
        "generated_by": "acmmm/paper_a/a5_2b_train_and_eval.py",
        "script_sha256": sha256_file(__file__),
        "n_new_runs": 225,
        "n_retained_ckpts": 450,
        "C1_K8N64_minus_K2N64_u80_UC": contrast("K8_N64", "K2_N64", 80, "UC_bal"),
        "C2_K8N256_minus_K8N64_u80_UC": contrast("K8_N256", "K8_N64", 80, "UC_bal"),
        "C1_u160_UC": contrast("K8_N64", "K2_N64", 160, "UC_bal"),
        "C2_u160_UC": contrast("K8_N256", "K8_N64", 160, "UC_bal"),
        "C1_u80_WP": contrast("K8_N64", "K2_N64", 80, "WP_bal"),
        "C2_u80_WP": contrast("K8_N256", "K8_N64", 80, "WP_bal"),
        "condition_means": cond_means,
        "csv_shas": {"eval": sha256_file(p_eval), "ret": sha256_file(p_ret),
                     "acq": sha256_file(p_acq), "ui": sha256_file(p_ui)},
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(R_DIR, "A5_2B_TRAIN_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"DONE A5-2B: C1={receipt['C1_K8N64_minus_K2N64_u80_UC']['mean']:+.5f}, C2={receipt['C2_K8N256_minus_K8N64_u80_UC']['mean']:+.5f}, elapsed={receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
