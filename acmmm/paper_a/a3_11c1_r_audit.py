"""A3-11C1-R Tasks 1–4 — Independent 680-checkpoint audit, acquisition tables, and gradient diagnostics.

ZERO production imports. ZERO training, ZERO optimizer steps, ZERO dev/eval access.
Reconstructs B600 raw PCA128 + video std, persists preprocessing privately with SHA-256,
evaluates all 680 checkpoints (primary: bg/sel/unsel; mechanism: A/B/equal_AB/exposure_weighted),
computes full-stream exact CE gradients without updates, and emits public CSVs + JSON receipt.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import os
import time
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
C0 = os.path.join(DATA, "paper_a-a3_11c0")
C1 = os.path.join(DATA, "paper_a-a3_11c1")
C1R = os.path.join(DATA, "paper_a-a3_11c1_r")
CKPT_DIR = os.path.join(C1, "checkpoints")
ALIGN_ZIP = os.path.join(DATA, "paper_a-a3_11a", "raw_meta", "alignments.zip")

TARGETS = ("cmd_mismatch", "col_mismatch")
SEEDS = (42, 1027, 3407, 67, 666)
DIST_LEVELS = ("k20_a0", "k20_a1", "k20_a2", "k200", "k600")
SCHEDULES = ("AA", "BB", "AB", "BA")
LAYER_GROUPS = {
    "e_v": ("e_v.lin1.weight", "e_v.lin1.bias", "e_v.lin2.weight", "e_v.lin2.bias"),
    "e_a": ("e_a.lin1.weight", "e_a.lin1.bias", "e_a.lin2.weight", "e_a.lin2.bias"),
    "trunk": ("trunk.weight", "trunk.bias"),
    "head": ("head.weight", "head.bias"),
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class StandaloneFUSE2(nn.Module):
    """Standalone copy matching a3_8b_core.Encoder + AsymArmModel(FUSE2) (zero production imports)."""
    def __init__(self, d_v: int = 768, d_a: int = 128, h: int = 64):
        super().__init__()
        self.e_v = nn.Module()
        self.e_v.lin1 = nn.Linear(d_v, h)
        self.e_v.lin2 = nn.Linear(h, h)
        self.e_a = nn.Module()
        self.e_a.lin1 = nn.Linear(d_a, h)
        self.e_a.lin2 = nn.Linear(h, h)
        self.trunk = nn.Linear(2 * h, h)
        self.head = nn.Linear(h, 2)

    def forward(self, x_v: torch.Tensor, x_a: torch.Tensor) -> torch.Tensor:
        zv = F.layer_norm(F.gelu(self.e_v.lin2(F.gelu(self.e_v.lin1(x_v)))), (64,))
        za = F.layer_norm(F.gelu(self.e_a.lin2(F.gelu(self.e_a.lin1(x_a)))), (64,))
        return self.head(F.gelu(self.trunk(torch.cat([zv, za], dim=-1))))


def roc_auc_indep(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    s_ord = s[order]
    i = 0
    while i < len(s_ord):
        j = i
        while j + 1 < len(s_ord) and s_ord[j + 1] == s_ord[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1))


def full_metrics(s: np.ndarray, y: np.ndarray, comp_y: np.ndarray, spks: np.ndarray) -> dict:
    """Raw unclipped stable NLL, U, AUROC, acc, signed margin, confidence, competing-rule agreement."""
    s = np.asarray(s, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    comp_y = np.asarray(comp_y, dtype=np.float64)
    p = np.where(s >= 0, 1.0 / (1.0 + np.exp(-s)), np.exp(s) / (1.0 + np.exp(s)))
    pred = (s >= 0.0).astype(np.float64)
    nll_vec = np.logaddexp(0.0, s) - y * s
    # Speaker-macro
    aucs = []
    for sp in sorted(set(str(x) for x in spks), key=lambda x: int(x[1:])):
        m = spks == sp
        aucs.append(roc_auc_indep(y[m], s[m]))
    nll = float(np.mean(nll_vec))
    return {
        "nll": nll,
        "u": float(math.log(2.0) - nll),
        "auroc": float(np.mean(aucs)),
        "acc": float(np.mean(pred == y)),
        "signed_margin": float(np.mean((2.0 * y - 1.0) * s)),
        "confidence": float(np.mean(np.maximum(p, 1.0 - p))),
        "comp_agree": float(np.mean(pred == comp_y)),
    }


def build_stream_arrays(b600: list[dict], raw_media: dict, feat_idx: dict, mode: str) -> dict:
    """mode in ('q0', 'q1_M0', 'q1_M1'). Returns (600, 16) arrays + speaker."""
    n = len(b600)
    ai = np.zeros((n, 16), dtype=np.int64)
    vi = np.zeros((n, 16), dtype=np.int64)
    yc = np.zeros((n, 16), dtype=np.int64)
    yk = np.zeros((n, 16), dtype=np.int64)
    sp = np.empty((n, 16), dtype="U8")
    for bi, blk in enumerate(b600):
        c0, c1 = blk["cmd_pair"]
        k0, k1 = blk["col_pair"]
        C = [[raw_media[(blk["spk"], r["code"])] for r in blk["cells"][f"{c}_{k}"]] for c in (c0, c1) for k in (k0, k1)]
        if mode == "q0":
            pairs = [(C[ci][0], C[ci][1]) for ci in range(4)] + [(C[i][ri], C[j][ri]) for (i, j) in ((0, 3), (1, 2)) for ri in (0, 1)]
        else:
            ip = ((0, 0), (1, 1)) if mode == "q1_M0" else ((0, 1), (1, 0))
            pairs = [(C[i][ri], C[j][rj]) for (i, j) in ((0, 1), (2, 3), (0, 2), (1, 3)) for ri, rj in ip]
        ri = 0
        for ra, rv in pairs:
            for xa, xv in ((ra, rv), (rv, ra)):
                ai[bi, ri] = feat_idx[(xa["spk"], xa["code"])]
                vi[bi, ri] = feat_idx[(xv["spk"], xv["code"])]
                yc[bi, ri] = int(xa["cmd"] != xv["cmd"])
                yk[bi, ri] = int(xa["col"] != xv["col"])
                sp[bi, ri] = blk["spk"]
                ri += 1
    return {"a_idx": ai, "v_idx": vi, "cmd_mismatch": yc, "col_mismatch": yk, "spk": sp}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(C1R, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    man = json.load(open(os.path.join(B5A, "nested_inventories_20fit_v2.json")))
    feat_path = os.path.join(B5A, "features", "b5a_all_features_private.npz")
    fb5 = np.load(feat_path, allow_pickle=False)
    sched_path = os.path.join(C1, "paired_schedules_v1.npz")
    sched_npz = np.load(sched_path, allow_pickle=False)
    runs = json.load(open(os.path.join(C0, "planned_runs_240_v1.json")))["runs"]
    pj = json.load(open(os.path.join(C0, "joint_pairing_ab_v1.json")))
    A_bin, B_bin = np.array(pj["A_bin"]), np.array(pj["B_bin"])

    feat_sha = sha256_file(feat_path)
    sched_sha = sha256_file(sched_path)

    # Task 1: Independently reconstruct B600 preprocessing & persist privately with SHA-256
    b600 = man["inventories"]["B600"]
    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    spks_arr, codes_arr = fb5["spks"], fb5["codes"]
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(spks_arr, codes_arr))}
    b600_recs = {(b["spk"], rc["code"]) for b in b600 for cl in b["cells"].values() for rc in cl}
    rm600 = np.array([(str(s), str(c)) in b600_recs for s, c in zip(spks_arr, codes_arr)])
    A_raw = fb5["audio_4bin"].astype(np.float32)
    V_raw = fb5["video_mean"].astype(np.float32)

    a_mu = A_raw[rm600].mean(0, keepdims=True)
    a_sd = A_raw[rm600].std(0, keepdims=True) + 1e-6
    _, _, Vt = np.linalg.svd(((A_raw[rm600] - a_mu) / a_sd).astype(np.float64), full_matrices=False)
    pca_vt128 = Vt[:128]
    A_f = (((A_raw - a_mu) / a_sd).astype(np.float64) @ pca_vt128.T).astype(np.float32)
    v_mu = V_raw[rm600].mean(0, keepdims=True)
    v_sd = V_raw[rm600].std(0, keepdims=True) + 1e-6
    V_f = ((V_raw - v_mu) / v_sd).astype(np.float32)

    pre_npz = os.path.join(C1R, "b600_preprocessing_private.npz")
    np.savez_compressed(pre_npz, a_mu=a_mu, a_sd=a_sd, pca_vt128=pca_vt128, v_mu=v_mu, v_sd=v_sd)
    pre_sha = sha256_file(pre_npz)

    A_t = torch.from_numpy(A_f).to(device)
    V_t = torch.from_numpy(V_f).to(device)

    st_q0 = build_stream_arrays(b600, raw_media, feat_idx, "q0")
    st_m0 = build_stream_arrays(b600, raw_media, feat_idx, "q1_M0")
    st_m1 = build_stream_arrays(b600, raw_media, feat_idx, "q1_M1")
    st_A = {k: np.where(A_bin[:, None] == 1, st_m1[k], st_m0[k]) for k in st_m0}
    st_B = {k: np.where(B_bin[:, None] == 1, st_m1[k], st_m0[k]) for k in st_m0}

    # Pre-cache tensors for fast exact gradients
    def to_t(st, idxs, target):
        bi = np.asarray(idxs, dtype=np.int64)
        return (
            torch.from_numpy(st["v_idx"][bi].reshape(-1)).to(device),
            torch.from_numpy(st["a_idx"][bi].reshape(-1)).to(device),
            torch.from_numpy(st[target][bi].reshape(-1)).to(device),
        )

    all600 = list(range(600))
    dist_sel = {dl: sorted(set(sched_npz[f"dist__{dl}__s42"][:80].reshape(-1).tolist())) for dl in DIST_LEVELS}
    dist_unsel = {dl: sorted(set(all600) - set(dist_sel[dl])) for dl in DIST_LEVELS}

    model = StandaloneFUSE2().to(device)

    primary_rows = []
    mech_rows = []
    grad_rows = []
    max_bg_acc_err = 0.0
    n_ckpts = 0
    fd_check = None

    def eval_stream(st, idxs, target, is_q1: bool) -> dict:
        other = "col_mismatch" if target == "cmd_mismatch" else "cmd_mismatch"
        vi, ai, yt = to_t(st, idxs, target)
        with torch.no_grad():
            lg = model(V_t[vi], A_t[ai])
            s = (lg[:, 1] - lg[:, 0]).cpu().numpy().astype(np.float64)
        y = st[target][idxs].reshape(-1)
        oy = st[other][idxs].reshape(-1)
        comp = (1 - oy) if is_q1 else oy
        return full_metrics(s, y, comp, st["spk"][idxs].reshape(-1))

    def grad_vec(vi, ai, yt) -> tuple[torch.Tensor, dict]:
        model.zero_grad(set_to_none=True)
        lg = model(V_t[vi], A_t[ai])
        loss = F.cross_entropy(lg, yt)
        loss.backward()
        named = {n: p.grad.detach().reshape(-1).clone() for n, p in model.named_parameters()}
        flat = torch.cat([named[n] for n, _ in model.named_parameters()])
        per_layer = {lg_name: float(torch.linalg.vector_norm(torch.cat([named[k] for k in keys])).item()) for lg_name, keys in LAYER_GROUPS.items()}
        return flat, per_layer

    for ri, cond in enumerate(runs):
        rid = cond["run_id"]
        target = cond["target"]
        alpha = float(cond["alpha"])
        is_mech = cond["family"] == "mechanism"
        steps = (40, 80) if is_mech else (40, 80, 120)

        for st in steps:
            cp = os.path.join(CKPT_DIR, f"{rid}__u{st}.pt")
            ck = torch.load(cp, map_location="cpu")
            assert ck["preprocessing_sha256"] == feat_sha
            assert ck["schedule_sha256"] == sched_sha
            assert ck["step"] == st and ck["condition"]["run_id"] == rid
            sd = ck["state_dict"]
            assert all(torch.isfinite(v).all() for v in sd.values())
            model.load_state_dict(sd)
            model.eval()
            n_ckpts += 1

            if is_mech:
                sc = cond["schedule"]
                m_bg = eval_stream(st_q0, all600, target, is_q1=False)
                m_A = eval_stream(st_A, all600, target, is_q1=True)
                m_B = eval_stream(st_B, all600, target, is_q1=True)
                m_eq = {k: 0.5 * (m_A[k] + m_B[k]) for k in m_A}
                if sc == "AA": m_exp = m_A
                elif sc == "BB": m_exp = m_B
                else: m_exp = m_eq
                max_bg_acc_err = max(max_bg_acc_err, abs(m_bg["acc"] - ck["fit_diag"]["bg"]["acc"]))
                mech_rows.append({
                    "run_id": rid, "schedule": sc, "target": target, "seed": cond["seed"], "step": st,
                    "bg_acc": m_bg["acc"], "bg_u": m_bg["u"], "bg_comp_agree": m_bg["comp_agree"],
                    "A_acc": m_A["acc"], "B_acc": m_B["acc"], "eq_acc": m_eq["acc"], "exp_acc": m_exp["acc"],
                    "exp_nll": m_exp["nll"], "exp_u": m_exp["u"], "exp_auroc": m_exp["auroc"],
                })
                # Exact gradients on exposure-weighted support
                g_bg, _ = grad_vec(*to_t(st_q0, all600, target))
                if sc == "AA":
                    g_d, pl_d = grad_vec(*to_t(st_A, all600, target))
                elif sc == "BB":
                    g_d, pl_d = grad_vec(*to_t(st_B, all600, target))
                else:
                    ga, _ = grad_vec(*to_t(st_A, all600, target))
                    gb, _ = grad_vec(*to_t(st_B, all600, target))
                    g_d = 0.5 * (ga + gb)
                    pl_d = {}
            else:
                dl = cond["dist_level"]
                is_q0_bg = cond["direction"] == "q0_bg_q1_dist"
                bg_st, d_st = (st_q0, st_m0) if is_q0_bg else (st_m0, st_q0)
                m_bg = eval_stream(bg_st, all600, target, is_q1=(not is_q0_bg))
                m_sel = eval_stream(d_st, dist_sel[dl], target, is_q1=is_q0_bg)
                m_uns = eval_stream(d_st, dist_unsel[dl], target, is_q1=is_q0_bg) if dist_unsel[dl] else None
                max_bg_acc_err = max(max_bg_acc_err, abs(m_bg["acc"] - ck["fit_diag"]["bg"]["acc"]))
                primary_rows.append({
                    "run_id": rid, "dist_level": dl, "target": target, "direction": cond["direction"],
                    "alpha": alpha, "seed": cond["seed"], "step": st,
                    "bg_acc": m_bg["acc"], "bg_nll": m_bg["nll"], "bg_u": m_bg["u"], "bg_auroc": m_bg["auroc"], "bg_comp_agree": m_bg["comp_agree"],
                    "sel_acc": m_sel["acc"], "sel_nll": m_sel["nll"], "sel_u": m_sel["u"], "sel_auroc": m_sel["auroc"], "sel_margin": m_sel["signed_margin"], "sel_conf": m_sel["confidence"],
                    "unsel_acc": m_uns["acc"] if m_uns else "",
                    "unsel_u": m_uns["u"] if m_uns else "",
                    "sel_minus_unsel_acc": (m_sel["acc"] - m_uns["acc"]) if m_uns else "",
                })
                g_bg, _ = grad_vec(*to_t(bg_st, all600, target))
                g_d, pl_d = grad_vec(*to_t(d_st, dist_sel[dl], target))

            nb = float(torch.linalg.vector_norm(g_bg).item())
            nd = float(torch.linalg.vector_norm(g_d).item())
            dot = float(torch.dot(g_bg, g_d).item())
            cos = (dot / (nb * nd)) if (nb > 0 and nd > 0) else 0.0
            ratio = ((alpha * nd) / ((1.0 - alpha) * nb)) if nb > 0 else float("nan")
            grad_rows.append({
                "run_id": rid, "family": cond["family"], "key": (cond["schedule"] if is_mech else cond["dist_level"]),
                "alpha": alpha, "target": target, "step": st,
                "norm_g_bg": nb, "norm_g_dist": nd, "dot": dot, "cos": cos, "weighted_norm_ratio": ratio,
            })

            # One finite-difference gradient check on first checkpoint (head.weight[0,0])
            if fd_check is None:
                vi, ai, yt = to_t(st_q0, all600[:20], target)
                model.zero_grad(set_to_none=True)
                F.cross_entropy(model(V_t[vi], A_t[ai]), yt).backward()
                an_g = float(model.head.weight.grad[0, 0].item())
                eps = 1e-3
                p0 = model.head.weight
                old_val = float(p0.data[0, 0].item())
                with torch.no_grad():
                    p0.data[0, 0] = old_val + eps
                    lp = float(F.cross_entropy(model(V_t[vi], A_t[ai]), yt).item())
                    p0.data[0, 0] = old_val - eps
                    lm = float(F.cross_entropy(model(V_t[vi], A_t[ai]), yt).item())
                    p0.data[0, 0] = old_val
                fd_g = (lp - lm) / (2.0 * eps)
                fd_check = {"analytic": an_g, "finite_diff": fd_g, "abs_err": abs(an_g - fd_g)}

        if (ri + 1) % 60 == 0 or (ri + 1) == len(runs):
            print(f"  [{ri+1}/{len(runs)}] audited (ckpts={n_ckpts}, elapsed={time.time()-t0:.1f}s)", flush=True)

    # Write public CSVs
    def write_csv(path, rows):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(os.path.join(P, "A3_11C1_R_PRIMARY_TABLE.csv"), primary_rows)
    write_csv(os.path.join(P, "A3_11C1_R_MECHANISM_TABLE.csv"), mech_rows)
    write_csv(os.path.join(P, "A3_11C1_R_GRAD_TABLE.csv"), grad_rows)

    # Compact summaries at u80
    pri_sum = {}
    for dl in DIST_LEVELS:
        for a in (0.01, 0.10):
            sub = [r for r in primary_rows if r["dist_level"] == dl and r["alpha"] == a and r["step"] == 80]
            uns = [r["unsel_acc"] for r in sub if r["unsel_acc"] != ""]
            pri_sum[f"{dl}__a{a}"] = {
                "bg_acc": float(np.mean([r["bg_acc"] for r in sub])),
                "sel_acc": float(np.mean([r["sel_acc"] for r in sub])),
                "unsel_acc": float(np.mean(uns)) if uns else None,
                "bg_comp_agree": float(np.mean([r["bg_comp_agree"] for r in sub])),
            }
    mech_sum = {}
    for sc in SCHEDULES:
        sub = [r for r in mech_rows if r["schedule"] == sc and r["step"] == 80]
        mech_sum[sc] = {
            "bg_acc": float(np.mean([r["bg_acc"] for r in sub])),
            "A_acc": float(np.mean([r["A_acc"] for r in sub])),
            "B_acc": float(np.mean([r["B_acc"] for r in sub])),
            "eq_acc": float(np.mean([r["eq_acc"] for r in sub])),
            "exp_acc": float(np.mean([r["exp_acc"] for r in sub])),
        }
    grad_sum = {}
    for key in ("k20_a0", "k200", "k600", "AA", "BB", "AB", "BA"):
        sub = [r for r in grad_rows if r["key"] == key and r["step"] == 80]
        grad_sum[key] = {
            "mean_norm_g_bg": float(np.mean([r["norm_g_bg"] for r in sub])),
            "mean_norm_g_dist": float(np.mean([r["norm_g_dist"] for r in sub])),
            "mean_cos": float(np.mean([r["cos"] for r in sub])),
            "mean_weighted_ratio": float(np.mean([r["weighted_norm_ratio"] for r in sub])),
        }

    rcpt = {
        "schema_version": "paper_a_a3_11c1_r_audit_receipt_v1",
        "status": "A3_11C1_R_AUDIT_COMPLETE",
        "date": "2026-12-30",
        "device": str(device),
        "elapsed_s": round(time.time() - t0, 2),
        "n_checkpoints_audited": n_ckpts,
        "preprocessing_private_sha256": pre_sha,
        "max_bg_acc_err_vs_c1_stored": max_bg_acc_err,
        "finite_diff_grad_check": fd_check,
        "primary_u80_summary": pri_sum,
        "mechanism_u80_summary": mech_sum,
        "gradient_u80_summary": grad_sum,
        "mechanism_u120_omitted_documented": True,
    }
    out_r = os.path.join(R, "A3_11C1_R_AUDIT_RECEIPT.json")
    json.dump(rcpt, open(out_r, "w"), indent=2, sort_keys=True)
    print(f"Wrote {out_r} (ckpts={n_ckpts}, bg_acc_err={max_bg_acc_err:.2e}, fd_err={fd_check['abs_err']:.2e}, elapsed={rcpt['elapsed_s']}s)")


if __name__ == "__main__":
    main()
