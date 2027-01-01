"""A5-2A Tasks 2 & 3 — Failure-conditioned GQA composition coverage (K2 vs K4, N=16).

60 corrective runs (5 seeds x 3 draws x 4 arms) + 5 shared seed-matched REPLAY128 controls = 65 runs.
Exact A4-1B/A5-1C2 MUL head initialized independently from CONTROLLED__MUL__s{seed}__e10.pt.
Fresh AdamW lr=1e-4, wd=1e-4, FP32, 160 updates, alpha=0.10.
Retains u80 and u160 weights + compact predictions at u0/10/20/40/80/160.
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
OUT_PRIV = os.path.join(DATA, "paper_a-a5_2a")
CKPT_DIR = os.path.join(OUT_PRIV, "checkpoints")
PRED_DIR = os.path.join(OUT_PRIV, "predictions")

SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = ["TB_R4_d0", "TB_R4_d1", "TB_R4_d2"]
ARMS = ["K2-A", "K2-B", "K4-A", "K4-B"]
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
    bundle = json.load(open(os.path.join(OUT_PRIV, "a5_2a_manifests_and_schedules_private.json")))

    # Pre-index CONTROLLED_v2 bg qids
    ctrl_qids = man["bg_CONTROLLED_v2_qids"]
    bg_vi = np.array([img_idx[str(raw_q[q]["imageId"])] for q in ctrl_qids], dtype=np.int64)
    bg_qi = np.array([q_idx[norm_q(raw_q[q]["question"])] for q in ctrl_qids], dtype=np.int64)
    bg_yi = np.array([v2i[norm_ans(raw_q[q]["answer"])] for q in ctrl_qids], dtype=np.int64)

    # Retention_v2 arrays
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
            comps.append(r[ci])
            preds.append(r[pi])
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
        vy, qyi, vn, qni = pd["vy"], pd["qyi"], pd["vn"], pd["qni"]
        n = pd["n"]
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

        R = (d11 - d22) / 2.0
        B = (d11 + d22) / 2.0
        V = (d11 + d12 - d21 - d22) / 4.0
        Q = (d11 + d21 - d12 - d22) / 4.0
        I = (d11 - d12 - d21 + d22) / 4.0

        p1 = L11.argmax(-1).cpu().numpy().astype(np.int32)
        p2 = L22.argmax(-1).cpu().numpy().astype(np.int32)
        sw1 = L12.argmax(-1).cpu().numpy().astype(np.int32)
        sw2 = L21.argmax(-1).cpu().numpy().astype(np.int32)

        m_mast = (p1 == yes_idx) & (p2 == no_idx)
        m_yn = (d11 >= 0) & (d22 < 0)
        m_comp = (~m_mast) & m_yn
        m_over = (~m_yn) & (R > 0)
        m_rev = (~m_yn) & (R < 0)
        m_neut = (~m_yn) & (R == 0)

        out = {
            "n_pairs": n,
            "strict_pair_acc": float(np.mean(m_mast)),
            "swap_strict_pair_acc": float(np.mean((sw1 == yes_idx) & (sw2 == no_idx))),
            "yn_pair_acc": float(np.mean(m_yn)),
            "top1_acc": float(0.5 * (np.mean(p1 == yes_idx) + np.mean(p2 == no_idx))),
            "ce": ce,
            "R_mean": float(np.mean(R)), "B_mean": float(np.mean(B)),
            "V_mean": float(np.mean(V)), "Q_mean": float(np.mean(Q)), "I_mean": float(np.mean(I)),
            "mastered": int(np.sum(m_mast)), "competitor": int(np.sum(m_comp)),
            "override": int(np.sum(m_over)), "reverse": int(np.sum(m_rev)), "neutral": int(np.sum(m_neut)),
        }
        if base_mask is not None:
            rep = int(np.sum((~base_mask) & m_mast))
            reg = int(np.sum(base_mask & (~m_mast)))
            ret = int(np.sum(base_mask & m_mast))
            out.update({"repaired": rep, "regressed": reg, "retained": ret,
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
        return {
            "overall_acc": float(np.mean(corr)),
            "yn_acc": float(np.mean(corr[ret_yn])),
            "non_yn_acc": float(np.mean(corr[~ret_yn])),
        }

    eval_rows = []
    ret_rows = []
    ui_exp_rows = []
    pred_dict = {}  # compact arrays per run tag at u0/u80/u160 (or all u)

    def eval_checkpoint(model, tag, sd, dk, arm, u, base_uc, base_wp, sel_d=None, unsel_d=None, exp_comps=None):
        if u in RETAIN_WEIGHT_UPDATES:
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, f"{tag}__u{u}.pt"))

        uc_m, uc_p1, uc_p2, _ = eval_pairs_2x2(model, uc_d, base_uc)
        wp_m, wp_p1, wp_p2, _ = eval_pairs_2x2(model, wp_d, base_wp)
        eval_rows.append({"tag": tag, "seed": sd, "draw": dk, "arm": arm, "update": u, "set": "UC_bal", **uc_m})
        eval_rows.append({"tag": tag, "seed": sd, "draw": dk, "arm": arm, "update": u, "set": "WP_bal", **wp_m})
        pred_dump = {"uc_p1": uc_p1, "uc_p2": uc_p2, "wp_p1": wp_p1, "wp_p2": wp_p2}

        if sel_d is not None and unsel_d is not None:
            sm, sp1, sp2, _ = eval_pairs_2x2(model, sel_d)
            um, up1, up2, _ = eval_pairs_2x2(model, unsel_d)
            eval_rows.append({"tag": tag, "seed": sd, "draw": dk, "arm": arm, "update": u, "set": "SELECTED_16", **sm})
            eval_rows.append({"tag": tag, "seed": sd, "draw": dk, "arm": arm, "update": u, "set": "UNSELECTED_16", **um})
            pred_dump["sel_p1"] = sp1; pred_dump["sel_p2"] = sp2
            pred_dump["unsel_p1"] = up1; pred_dump["unsel_p2"] = up2

        if dk != "SHARED":
            uipd = ui_d[dk]
            uim, uip1, uip2, uimast = eval_pairs_2x2(model, uipd)
            pred_dump["ui_p1"] = uip1; pred_dump["ui_p2"] = uip2
            if exp_comps is not None:
                by_c = collections.defaultdict(list)
                for i, c in enumerate(uipd["comps"]):
                    by_c[c].append(float(uimast[i]))
                exp_v = [float(np.mean(vs)) for c, vs in by_c.items() if c in exp_comps]
                unexp_v = [float(np.mean(vs)) for c, vs in by_c.items() if c not in exp_comps]
                ui_exp_rows.append({
                    "tag": tag, "seed": sd, "draw": dk, "arm": arm, "update": u,
                    "ui_all_pair_acc": uim["strict_pair_acc"],
                    "n_exposed_comps": len(exp_v),
                    "ui_exposed_macro": float(np.mean(exp_v)) if exp_v else float("nan"),
                    "n_unexposed_comps": len(unexp_v),
                    "ui_unexposed_macro": float(np.mean(unexp_v)) if unexp_v else float("nan"),
                })

        if u in RET_UPDATES:
            rm = eval_ret(model)
            ret_rows.append({"tag": tag, "seed": sd, "draw": dk, "arm": arm, "update": u, **rm})

        np.savez_compressed(os.path.join(PRED_DIR, f"{tag}__u{u}.npz"), **pred_dump)

    # Run 5 REPLAY128 controls + 60 corrective runs
    for sd in SEEDS:
        init_path = os.path.join(A51C2, "checkpoints", f"CONTROLLED__MUL__s{sd}__e10.pt")
        init_state = torch.load(init_path, map_location=device, weights_only=True)
        bg_sched = bundle["bg_sched_idx"][str(sd)]

        # Get baseline u0 masks for transitions
        base_m = VQAHead("MUL", n_cls).to(device)
        base_m.load_state_dict(init_state)
        _, _, _, base_uc = eval_pairs_2x2(base_m, uc_d)
        _, _, _, base_wp = eval_pairs_2x2(base_m, wp_d)

        # 1. REPLAY128 control
        model = VQAHead("MUL", n_cls).to(device)
        model.load_state_dict(init_state)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        rtag = f"REPLAY128__s{sd}"
        eval_checkpoint(model, rtag, sd, "SHARED", "REPLAY128", 0, base_uc, base_wp)
        for u in range(1, UPDATES + 1):
            model.train()
            bi = np.array(bg_sched[u - 1], dtype=np.int64)
            vb, qb = V_t[bg_vi[bi]], Q_t[bg_qi[bi]]
            yb = torch.from_numpy(bg_yi[bi]).to(device, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(vb, qb), yb)
            loss.backward()
            opt.step()
            if u in SAVE_UPDATES:
                eval_checkpoint(model, rtag, sd, "SHARED", "REPLAY128", u, base_uc, base_wp)
        print(f"DONE {rtag}", flush=True)

        # 2. 3 draws x 4 arms = 12 corrective runs for this seed
        for dk in DRAWS:
            inst = bundle["instances"][f"{dk}__s{sd}"]
            for arm in ARMS:
                sel_list = inst["arms"][arm]
                unsel_arm = {"K2-A": "K2-B", "K2-B": "K2-A", "K4-A": "K4-B", "K4-B": "K4-A"}[arm]
                unsel_list = inst["arms"][unsel_arm]
                sel_d = orient_pairs(sel_list, 0, 1, 2, 3)
                unsel_d = orient_pairs(unsel_list, 0, 1, 2, 3)
                exp_comps = set(inst["arm_comps"][arm])
                c_sched = inst["corr_schedules"][arm]

                # Precompute endpoint arrays for the 16 corrective pairs
                c_vi1 = np.array([img_idx[str(raw_q[r[0]]["imageId"])] for r in sel_list], dtype=np.int64)
                c_qi1 = np.array([q_idx[norm_q(raw_q[r[0]]["question"])] for r in sel_list], dtype=np.int64)
                c_y1 = np.array([v2i[norm_ans(raw_q[r[0]]["answer"])] for r in sel_list], dtype=np.int64)
                c_vi2 = np.array([img_idx[str(raw_q[r[1]]["imageId"])] for r in sel_list], dtype=np.int64)
                c_qi2 = np.array([q_idx[norm_q(raw_q[r[1]]["question"])] for r in sel_list], dtype=np.int64)
                c_y2 = np.array([v2i[norm_ans(raw_q[r[1]]["answer"])] for r in sel_list], dtype=np.int64)

                model = VQAHead("MUL", n_cls).to(device)
                model.load_state_dict(init_state)
                opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
                tag = f"{dk}__s{sd}__{arm}"
                eval_checkpoint(model, tag, sd, dk, arm, 0, base_uc, base_wp, sel_d, unsel_d, exp_comps)
                for u in range(1, UPDATES + 1):
                    model.train()
                    bi = np.array(bg_sched[u - 1], dtype=np.int64)
                    ci = np.array(c_sched[u - 1], dtype=np.int64)
                    cv = torch.from_numpy(np.concatenate([bg_vi[bi], c_vi1[ci], c_vi2[ci]])).to(device)
                    cq = torch.from_numpy(np.concatenate([bg_qi[bi], c_qi1[ci], c_qi2[ci]])).to(device)
                    cy = torch.from_numpy(np.concatenate([bg_yi[bi], c_y1[ci], c_y2[ci]])).to(device, dtype=torch.long)
                    opt.zero_grad(set_to_none=True)
                    logits = model(V_t[cv], Q_t[cq])
                    l_bg = criterion(logits[:128], cy[:128])
                    l_corr = criterion(logits[128:], cy[128:])
                    loss = (1.0 - ALPHA) * l_bg + ALPHA * l_corr
                    loss.backward()
                    opt.step()
                    if u in SAVE_UPDATES:
                        eval_checkpoint(model, tag, sd, dk, arm, u, base_uc, base_wp, sel_d, unsel_d, exp_comps)
                print(f"DONE {tag}", flush=True)

    # Write CSVs
    def wcsv(path, rows):
        keys = sorted({k for r in rows for k in r.keys()})
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    p_eval = os.path.join(P, "A5_2A_EVAL_RESULTS.csv")
    p_ret = os.path.join(P, "A5_2A_RETENTION_RESULTS.csv")
    p_ui = os.path.join(P, "A5_2A_UI_EXPOSURE_RESULTS.csv")
    wcsv(p_eval, eval_rows)
    wcsv(p_ret, ret_rows)
    wcsv(p_ui, ui_exp_rows)

    # Compute primary K4 - K2 contrast on UC_bal strict_pair_acc at u80 (avg rotations within draw, draws within seed)
    def paired_contrast(set_name, u, metric="strict_pair_acc"):
        seed_diffs = []
        k4_seeds, k2_seeds, rp_seeds = [], [], []
        for sd in SEEDS:
            d_diffs, d_k4, d_k2 = [], [], []
            for dk in DRAWS:
                k4 = np.mean([r[metric] for r in eval_rows if r["seed"] == sd and r["draw"] == dk and r["arm"] in ("K4-A", "K4-B") and r["update"] == u and r["set"] == set_name])
                k2 = np.mean([r[metric] for r in eval_rows if r["seed"] == sd and r["draw"] == dk and r["arm"] in ("K2-A", "K2-B") and r["update"] == u and r["set"] == set_name])
                d_diffs.append(float(k4 - k2)); d_k4.append(float(k4)); d_k2.append(float(k2))
            rp = float([r[metric] for r in eval_rows if r["seed"] == sd and r["arm"] == "REPLAY128" and r["update"] == u and r["set"] == set_name][0])
            seed_diffs.append(float(np.mean(d_diffs)))
            k4_seeds.append(float(np.mean(d_k4)))
            k2_seeds.append(float(np.mean(d_k2)))
            rp_seeds.append(rp)
        arr = np.array(seed_diffs)
        return {
            "seed_diffs": {str(sd): round(float(d), 6) for sd, d in zip(SEEDS, seed_diffs)},
            "mean": round(float(np.mean(arr)), 6),
            "sd": round(float(np.std(arr, ddof=1)), 6),
            "min": round(float(np.min(arr)), 6),
            "max": round(float(np.max(arr)), 6),
            "pos_neg_tie": [int(np.sum(arr > 1e-12)), int(np.sum(arr < -1e-12)), int(np.sum(np.abs(arr) <= 1e-12))],
            "k4_mean": round(float(np.mean(k4_seeds)), 6),
            "k2_mean": round(float(np.mean(k2_seeds)), 6),
            "replay128_mean": round(float(np.mean(rp_seeds)), 6),
            "k4_minus_replay": round(float(np.mean(k4_seeds) - np.mean(rp_seeds)), 6),
            "k2_minus_replay": round(float(np.mean(k2_seeds) - np.mean(rp_seeds)), 6),
        }

    primary_u80_uc = paired_contrast("UC_bal", 80)
    sec_u160_uc = paired_contrast("UC_bal", 160)
    sec_u80_wp = paired_contrast("WP_bal", 80)
    sec_u160_wp = paired_contrast("WP_bal", 160)

    receipt = {
        "schema_version": "paper_a_a5_2a_train_receipt_v1",
        "stage": "A5-2A",
        "date": "2027-01-01",
        "status": "A5_2A_TRAIN_EVAL_COMPLETE",
        "generated_by": "acmmm/paper_a/a5_2a_train_and_eval.py",
        "script_sha256": sha256_file(__file__),
        "n_runs": 65,
        "n_retained_ckpts": 65 * len(RETAIN_WEIGHT_UPDATES),
        "primary_u80_UC_bal_K4_minus_K2": primary_u80_uc,
        "secondary_u160_UC_bal_K4_minus_K2": sec_u160_uc,
        "secondary_u80_WP_bal_K4_minus_K2": sec_u80_wp,
        "secondary_u160_WP_bal_K4_minus_K2": sec_u160_wp,
        "csv_shas": {
            "eval": sha256_file(p_eval),
            "ret": sha256_file(p_ret),
            "ui_exp": sha256_file(p_ui),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(R_DIR, "A5_2A_TRAIN_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"DONE A5-2A TRAIN/EVAL: primary K4-K2 u80 UC={primary_u80_uc['mean']:+.5f} (sd={primary_u80_uc['sd']:.5f}), elapsed={receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
