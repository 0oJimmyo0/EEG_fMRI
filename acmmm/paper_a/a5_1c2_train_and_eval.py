"""A5-1C2 Tasks 2, 3, 4 — GQA frozen-feature baseline training, evaluation, and corrective eligibility.

Reuses exact A4-1B VQAHead (QONLY, IONLY, ADD, MUL) on frozen 512-D CLIP ViT-B/16 features.
2 v2 backgrounds (CONTROLLED primary, NATURAL secondary) x 4 heads x 5 seeds = 40 runs.
Saves checkpoints at epochs [0, 1, 2, 5, 10] (200 checkpoints total).
No corrective training, no early stopping, no evaluation-derived vocabulary.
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
OUT_PRIV = os.path.join(DATA, "paper_a-a5_1c2")
CKPT_DIR = os.path.join(OUT_PRIV, "checkpoints")
PRED_DIR = os.path.join(OUT_PRIV, "predictions")

SEEDS = [42, 1027, 3407, 67, 666]
HEADS = ["QONLY", "IONLY", "ADD", "MUL"]
BACKGROUNDS = ["CONTROLLED", "NATURAL"]
EPOCHS = 10
SAVE_EPOCHS = [0, 1, 2, 5, 10]
BATCH = 256
LR = 1e-3
WD = 1e-4


class VQAHead(nn.Module):
    """Exact copy of acmmm/paper_a/a4_1b_train_and_eval.py::VQAHead."""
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
        if self.mode == "QONLY":
            z = hq
        elif self.mode == "IONLY":
            z = hv
        elif self.mode == "ADD":
            z = torch.cat([hv, hq], dim=-1)
        elif self.mode == "MUL":
            z = torch.cat([hv, hq, hv * hq], dim=-1)
        else:
            raise ValueError(self.mode)
        return self.cls(z)


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower().rstrip("?.!")).strip()


def norm_ans(a: str) -> str:
    return a.strip().lower()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def forward_indices(model: nn.Module, V_t: torch.Tensor, Q_t: torch.Tensor,
                    vi: np.ndarray, qi: np.ndarray, yi: np.ndarray,
                    yes_idx: int, no_idx: int, batch: int = 2048) -> dict:
    """Compute top-1 pred, binary-restricted pred, and exact per-example NLL (where y>=0)."""
    model.eval()
    n = len(vi)
    preds = np.empty(n, dtype=np.int32)
    bpreds = np.empty(n, dtype=np.int32)
    nll_sum = 0.0
    n_valid = 0
    for i in range(0, n, batch):
        vb = V_t[vi[i:i + batch]]
        qb = Q_t[qi[i:i + batch]]
        logits = model(vb, qb)
        p = logits.argmax(dim=-1)
        preds[i:i + batch] = p.cpu().numpy().astype(np.int32)
        yb_np = yi[i:i + batch]
        m = yb_np >= 0
        if np.any(m):
            yt = torch.from_numpy(yb_np[m]).to(logits.device, dtype=torch.long)
            nll_sum += float(F.cross_entropy(logits[torch.from_numpy(m).to(logits.device)], yt, reduction="sum").item())
            n_valid += int(np.sum(m))
        ly = logits[:, yes_idx]
        ln = logits[:, no_idx]
        bp = torch.where(ly >= ln, torch.full_like(p, yes_idx), torch.full_like(p, no_idx))
        bpreds[i:i + batch] = bp.cpu().numpy().astype(np.int32)
    return {"preds": preds, "bpreds": bpreds, "nll_sum": nll_sum, "n_valid": n_valid}


def score_pairs(p1, p2, bp1, bp2, y1, y2, nll1_sum, nll2_sum, nv1, nv2):
    n = len(y1)
    c1 = (p1 == y1)
    c2 = (p2 == y2)
    bc1 = (bp1 == y1)
    bc2 = (bp2 == y2)
    same_p = (p1 == p2)
    mastered = int(np.sum(c1 & c2))
    partial = int(np.sum(c1 ^ c2))
    comp_fail = int(np.sum((~c1) & (~c2)))
    strict_elig = int(np.sum(same_p & (c1 ^ c2)))
    full_vs_res_diff = int(np.sum(p1 != bp1) + np.sum(p2 != bp2))
    nv = nv1 + nv2
    return {
        "n_pairs": n,
        "top1_acc": float((np.sum(c1) + np.sum(c2)) / (2 * n)),
        "strict_pair_acc": float(mastered / n),
        "yn_acc": float((np.sum(bc1) + np.sum(bc2)) / (2 * n)),
        "yn_pair_acc": float(np.sum(bc1 & bc2) / n),
        "nll": float((nll1_sum + nll2_sum) / nv) if nv > 0 else float("nan"),
        "full_vs_res_diff_rate": float(full_vs_res_diff / (2 * n)),
        "mastered": mastered,
        "partial": partial,
        "complete_failure": comp_fail,
        "eligible": partial + comp_fail,
        "strict_eligible": strict_elig,
        "same_pred_count": int(np.sum(same_p)),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(PRED_DIR, exist_ok=True)
    os.makedirs(R_DIR, exist_ok=True)

    # Load frozen vocab from preflight
    vocab_path = os.path.join(OUT_PRIV, "gqa_controlled_vocab_private.json")
    vocab = json.load(open(vocab_path))
    v2i = {w: i for i, w in enumerate(vocab)}
    n_cls = len(vocab)
    yes_idx, no_idx = v2i["yes"], v2i["no"]

    # Load frozen CLIP caches onto GPU
    img_ids = json.load(open(os.path.join(A51C1, "gqa_clip_image_ids_private.json")))
    img_idx = {str(x): i for i, x in enumerate(img_ids)}
    q_list = json.load(open(os.path.join(A51C1, "gqa_clip_norm_questions_index_private.json")))
    q_idx = {s: i for i, s in enumerate(q_list)}
    V_all = np.load(os.path.join(A51C1, "gqa_clip_vitb16_images_fp16_private.npy")).astype(np.float32)
    Q_all = np.load(os.path.join(A51C1, "gqa_clip_vitb16_q_embs_fp16_private.npy")).astype(np.float32)
    V_t = torch.from_numpy(V_all).to(device)
    Q_t = torch.from_numpy(Q_all).to(device)
    del V_all, Q_all

    # Load raw questions & manifests
    raw_q = json.load(open(TR_Q))
    man = json.load(open(os.path.join(A51C1, "a5_1c1_role_manifests_v2_private.json")))
    probes = json.load(open(os.path.join(A51C1, "a5_1c1_balanced_probes_private.json")))
    designs = json.load(open(A51B_DES))["designs"]

    def build_q_arrays(qids):
        n = len(qids)
        vi = np.empty(n, dtype=np.int64)
        qi = np.empty(n, dtype=np.int64)
        yi = np.empty(n, dtype=np.int64)
        is_yn = np.zeros(n, dtype=bool)
        for i, qid in enumerate(qids):
            rec = raw_q[qid]
            vi[i] = img_idx[str(rec["imageId"])]
            qi[i] = q_idx[norm_q(rec["question"])]
            ans = norm_ans(rec["answer"])
            yi[i] = v2i.get(ans, -100)
            is_yn[i] = (ans in ("yes", "no"))
        return vi, qi, yi, is_yn

    def build_pair_arrays(plist, group_idx=5):
        n = len(plist)
        q1s = [r[0] for r in plist]
        q2s = [r[2] for r in plist]
        vi1, qi1, y1, _ = build_q_arrays(q1s)
        vi2, qi2, y2, _ = build_q_arrays(q2s)
        groups = [r[group_idx] for r in plist]
        return {"vi1": vi1, "qi1": qi1, "y1": y1, "vi2": vi2, "qi2": qi2, "y2": y2, "groups": groups, "n": n}

    bg_arrays = {}
    for bg in BACKGROUNDS:
        key = "bg_CONTROLLED_v2_qids" if bg == "CONTROLLED" else "bg_NATURAL_v2_qids"
        vi, qi, yi, _ = build_q_arrays(man[key])
        bg_arrays[bg] = (vi, qi, yi)
        print(f"BG {bg}: n={len(vi)}, valid={(yi >= 0).sum()}, oov={(yi < 0).sum()}", flush=True)

    ret_vi, ret_qi, ret_yi, ret_yn = build_q_arrays(man["retention_qids"])
    uc_data = build_pair_arrays(probes["uc_bal"], group_idx=5)
    wp_data = build_pair_arrays(probes["wp_bal"], group_idx=6)

    # Per-draw UI banks and fit banks (TB_R4_d0/d1/d2)
    draw_keys = sorted(designs.keys())
    ui_data = {}
    fit_data = {}
    for dk in draw_keys:
        dd = designs[dk]
        ui_rows = []
        for comp, plist in sorted(dd["ui_bank_per_comp"].items()):
            ui_rows.extend(plist)
        ui_data[dk] = build_pair_arrays(ui_rows, group_idx=4)
        fit_rows = []
        for comp, plist in sorted(dd["control_K8_N256"].items()):
            fit_rows.extend(plist)
        fit_data[dk] = build_pair_arrays(fit_rows, group_idx=4)

    all_rows = []
    elig_rows = []
    run_logs = []
    # Store epoch-10 eligibility masks for cross-seed overlap
    e10_elig_masks = {}  # (bg, head, dk) -> list of binary masks [seed]
    e10_selig_masks = {}

    def eval_pair_set(model, pdata):
        o1 = forward_indices(model, V_t, Q_t, pdata["vi1"], pdata["qi1"], pdata["y1"], yes_idx, no_idx)
        o2 = forward_indices(model, V_t, Q_t, pdata["vi2"], pdata["qi2"], pdata["y2"], yes_idx, no_idx)
        agg = score_pairs(o1["preds"], o2["preds"], o1["bpreds"], o2["bpreds"],
                          pdata["y1"], pdata["y2"], o1["nll_sum"], o2["nll_sum"], o1["n_valid"], o2["n_valid"])
        by_g = collections.defaultdict(list)
        for i, g in enumerate(pdata["groups"]):
            by_g[g].append(i)
        macro_top1 = []
        macro_pair = []
        macro_yn_pair = []
        per_g = {}
        for g, idxs in sorted(by_g.items()):
            idx = np.array(idxs, dtype=np.int64)
            gs = score_pairs(o1["preds"][idx], o2["preds"][idx], o1["bpreds"][idx], o2["bpreds"][idx],
                             pdata["y1"][idx], pdata["y2"][idx], 0.0, 0.0, 0, 0)
            gs.pop("nll", None)
            per_g[g] = gs
            macro_top1.append(gs["top1_acc"])
            macro_pair.append(gs["strict_pair_acc"])
            macro_yn_pair.append(gs["yn_pair_acc"])
        agg["macro_top1_acc"] = float(np.mean(macro_top1))
        agg["macro_strict_pair_acc"] = float(np.mean(macro_pair))
        agg["macro_yn_pair_acc"] = float(np.mean(macro_yn_pair))
        return agg, per_g, o1, o2

    def eval_retention(model):
        o = forward_indices(model, V_t, Q_t, ret_vi, ret_qi, ret_yi, yes_idx, no_idx, batch=4096)
        preds = o["preds"]
        corr = (preds == ret_yi)
        yn_m = ret_yn
        nyn_m = ~ret_yn
        return {
            "n": len(ret_yi),
            "overall_acc": float(np.mean(corr)),
            "overall_nll": float(o["nll_sum"] / max(1, o["n_valid"])),
            "overall_oov": int(np.sum(ret_yi < 0)),
            "yn_n": int(np.sum(yn_m)),
            "yn_acc": float(np.mean(corr[yn_m])),
            "non_yn_n": int(np.sum(nyn_m)),
            "non_yn_acc": float(np.mean(corr[nyn_m])),
        }

    def eval_and_save(model, bg, head, seed, ep, updates, ex_seen, ex_valid):
        ckpt_path = os.path.join(CKPT_DIR, f"{bg}__{head}__s{seed}__e{ep}.pt")
        torch.save(model.state_dict(), ckpt_path)

        uc_agg, uc_g, uc_o1, uc_o2 = eval_pair_set(model, uc_data)
        wp_agg, wp_g, wp_o1, wp_o2 = eval_pair_set(model, wp_data)
        ret_m = eval_retention(model)

        base_row = {"bg": bg, "head": head, "seed": seed, "epoch": ep,
                    "updates": updates, "examples_seen": ex_seen, "examples_valid": ex_valid}
        all_rows.append({**base_row, "regime": "UC_bal", **uc_agg})
        all_rows.append({**base_row, "regime": "WP_bal", **wp_agg})
        all_rows.append({**base_row, "regime": "retention_v2",
                         "n_pairs": 0, "top1_acc": ret_m["overall_acc"],
                         "yn_acc": ret_m["yn_acc"], "non_yn_acc": ret_m["non_yn_acc"],
                         "nll": ret_m["overall_nll"], "oov": ret_m["overall_oov"]})

        pred_dump = {
            "uc_p1": uc_o1["preds"], "uc_p2": uc_o2["preds"],
            "wp_p1": wp_o1["preds"], "wp_p2": wp_o2["preds"],
            "uc_bp1": uc_o1["bpreds"], "uc_bp2": uc_o2["bpreds"],
            "wp_bp1": wp_o1["bpreds"], "wp_bp2": wp_o2["bpreds"],
        }
        for dk in draw_keys:
            ui_agg, ui_g, ui_o1, ui_o2 = eval_pair_set(model, ui_data[dk])
            fit_agg, fit_g, fit_o1, fit_o2 = eval_pair_set(model, fit_data[dk])
            all_rows.append({**base_row, "regime": f"UI__{dk}", **ui_agg})
            all_rows.append({**base_row, "regime": f"FIT_K8N256__{dk}", **fit_agg})
            pred_dump[f"ui_{dk}_p1"] = ui_o1["preds"]
            pred_dump[f"ui_{dk}_p2"] = ui_o2["preds"]
            pred_dump[f"fit_{dk}_p1"] = fit_o1["preds"]
            pred_dump[f"fit_{dk}_p2"] = fit_o2["preds"]

            if ep == 10:
                c1 = (fit_o1["preds"] == fit_data[dk]["y1"])
                c2 = (fit_o2["preds"] == fit_data[dk]["y2"])
                sp = (fit_o1["preds"] == fit_o2["preds"])
                em = (~(c1 & c2)).astype(np.int8)
                sm = (sp & (c1 ^ c2)).astype(np.int8)
                e10_elig_masks.setdefault((bg, head, dk), []).append(em)
                e10_selig_masks.setdefault((bg, head, dk), []).append(sm)
                # Per-composition feasibility for K2 (8/comp), K4 (4/comp), K8 (2/comp)
                e_mins = [g["eligible"] for g in fit_g.values()]
                s_mins = [g["strict_eligible"] for g in fit_g.values()]
                elig_rows.append({
                    "bg": bg, "head": head, "seed": seed, "draw": dk,
                    "n_comps": len(fit_g),
                    "mastered": fit_agg["mastered"],
                    "partial": fit_agg["partial"],
                    "complete_failure": fit_agg["complete_failure"],
                    "eligible": fit_agg["eligible"],
                    "strict_eligible": fit_agg["strict_eligible"],
                    "elig_min_comp": int(min(e_mins)),
                    "elig_max_comp": int(max(e_mins)),
                    "strict_elig_min_comp": int(min(s_mins)),
                    "strict_elig_max_comp": int(max(s_mins)),
                    "k8_feasible_elig": int(sum(1 for x in e_mins if x >= 2)),
                    "k4_feasible_elig": int(sum(1 for x in e_mins if x >= 4)),
                    "k2_feasible_elig": int(sum(1 for x in e_mins if x >= 8)),
                    "k8_feasible_strict": int(sum(1 for x in s_mins if x >= 2)),
                    "k4_feasible_strict": int(sum(1 for x in s_mins if x >= 4)),
                    "k2_feasible_strict": int(sum(1 for x in s_mins if x >= 8)),
                })

        np.savez_compressed(os.path.join(PRED_DIR, f"{bg}__{head}__s{seed}__e{ep}.npz"), **pred_dump)

    for bg in BACKGROUNDS:
        bg_vi, bg_qi, bg_yi = bg_arrays[bg]
        n_bg = len(bg_vi)
        criterion = nn.CrossEntropyLoss(ignore_index=-100, reduction="mean")
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            epoch_perms = [rng.permutation(n_bg) for _ in range(EPOCHS)]
            for head in HEADS:
                t_run = time.time()
                set_seed(sd)
                model = VQAHead(head, n_cls).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
                updates = 0
                ex_seen = 0
                ex_valid = 0
                # Epoch 0
                eval_and_save(model, bg, head, sd, 0, updates, ex_seen, ex_valid)
                for ep in range(1, EPOCHS + 1):
                    model.train()
                    perm = epoch_perms[ep - 1]
                    ep_loss_sum = 0.0
                    ep_steps = 0
                    for i in range(0, n_bg, BATCH):
                        bi = perm[i:i + BATCH]
                        vb = V_t[bg_vi[bi]]
                        qb = Q_t[bg_qi[bi]]
                        yb_np = bg_yi[bi]
                        nv = int(np.sum(yb_np >= 0))
                        ex_seen += len(bi)
                        ex_valid += nv
                        if nv == 0:
                            continue
                        yb = torch.from_numpy(yb_np).to(device, dtype=torch.long)
                        opt.zero_grad(set_to_none=True)
                        logits = model(vb, qb)
                        loss = criterion(logits, yb)
                        loss.backward()
                        opt.step()
                        updates += 1
                        ep_loss_sum += float(loss.item())
                        ep_steps += 1
                    if ep in SAVE_EPOCHS:
                        eval_and_save(model, bg, head, sd, ep, updates, ex_seen, ex_valid)
                dt = round(time.time() - t_run, 2)
                run_logs.append({"bg": bg, "head": head, "seed": sd, "updates": updates,
                                 "examples_seen": ex_seen, "examples_valid": ex_valid, "elapsed_s": dt})
                print(f"RUN {bg}__{head}__s{sd}: updates={updates}, valid={ex_valid}/{ex_seen}, dt={dt}s", flush=True)

    # Save CSVs
    eval_csv = os.path.join(P, "A5_1C2_EVAL_RESULTS.csv")
    all_keys = sorted({k for r in all_rows for k in r.keys()})
    with open(eval_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        w.writerows(all_rows)

    elig_csv = os.path.join(P, "A5_1C2_ELIGIBILITY_SUMMARY.csv")
    e_keys = list(elig_rows[0].keys())
    with open(elig_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=e_keys)
        w.writeheader()
        w.writerows(elig_rows)

    # Cross-seed eligibility overlap at epoch 10
    overlap_summary = {}
    for (bg, head, dk), masks in sorted(e10_elig_masks.items()):
        mat = np.stack(masks, axis=0)  # (5, 256)
        all5 = int(np.sum(np.all(mat == 1, axis=0)))
        any1 = int(np.sum(np.any(mat == 1, axis=0)))
        smat = np.stack(e10_selig_masks[(bg, head, dk)], axis=0)
        s_all5 = int(np.sum(np.all(smat == 1, axis=0)))
        s_any1 = int(np.sum(np.any(smat == 1, axis=0)))
        overlap_summary[f"{bg}__{head}__{dk}"] = {
            "elig_all5": all5, "elig_any": any1,
            "strict_elig_all5": s_all5, "strict_elig_any": s_any1,
        }

    # Build compact epoch-10 summary table for receipt
    e10_summary = {}
    for bg in BACKGROUNDS:
        for head in HEADS:
            for reg in ["UC_bal", "WP_bal", "retention_v2"]:
                sub = [r for r in all_rows if r["bg"] == bg and r["head"] == head and r["epoch"] == 10 and r["regime"] == reg]
                k = f"{bg}__{head}__{reg}"
                if reg == "retention_v2":
                    e10_summary[k] = {
                        "overall_acc_mean": round(float(np.mean([r["top1_acc"] for r in sub])), 5),
                        "yn_acc_mean": round(float(np.mean([r["yn_acc"] for r in sub])), 5),
                        "non_yn_acc_mean": round(float(np.mean([r["non_yn_acc"] for r in sub])), 5),
                        "nll_mean": round(float(np.mean([r["nll"] for r in sub])), 5),
                    }
                else:
                    e10_summary[k] = {
                        "top1_acc_mean": round(float(np.mean([r["top1_acc"] for r in sub])), 5),
                        "strict_pair_acc_mean": round(float(np.mean([r["strict_pair_acc"] for r in sub])), 5),
                        "strict_pair_acc_sd": round(float(np.std([r["strict_pair_acc"] for r in sub], ddof=1)), 5),
                        "yn_pair_acc_mean": round(float(np.mean([r["yn_pair_acc"] for r in sub])), 5),
                        "nll_mean": round(float(np.mean([r["nll"] for r in sub])), 5),
                    }
            # Macro UI across draws (average draws within seed first!)
            for metric in ["strict_pair_acc", "top1_acc", "yn_pair_acc", "macro_strict_pair_acc"]:
                seed_vals = []
                for sd in SEEDS:
                    d_vals = [r[metric] for r in all_rows
                              if r["bg"] == bg and r["head"] == head and r["epoch"] == 10 and r["seed"] == sd and r["regime"].startswith("UI__")]
                    seed_vals.append(float(np.mean(d_vals)))
                e10_summary.setdefault(f"{bg}__{head}__UI_macro", {})[f"{metric}_mean"] = round(float(np.mean(seed_vals)), 5)
                if metric == "strict_pair_acc":
                    e10_summary[f"{bg}__{head}__UI_macro"]["strict_pair_acc_sd"] = round(float(np.std(seed_vals, ddof=1)), 5)

    receipt = {
        "schema_version": "paper_a_a5_1c2_train_receipt_v1",
        "stage": "A5-1C2",
        "date": "2027-01-01",
        "status": "A5_1C2_TRAIN_EVAL_COMPLETE",
        "generated_by": "acmmm/paper_a/a5_1c2_train_and_eval.py",
        "script_sha256": sha256_file(__file__),
        "n_runs": len(run_logs),
        "n_checkpoints": len(run_logs) * len(SAVE_EPOCHS),
        "n_eval_rows": len(all_rows),
        "n_elig_rows": len(elig_rows),
        "vocab_size": n_cls,
        "vocab_private_sha256": sha256_file(vocab_path),
        "eval_csv_sha256": sha256_file(eval_csv),
        "elig_csv_sha256": sha256_file(elig_csv),
        "run_logs": run_logs,
        "e10_summary": e10_summary,
        "e10_cross_seed_overlap": overlap_summary,
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(R_DIR, "A5_1C2_TRAIN_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"DONE A5-1C2 TRAIN/EVAL: runs={len(run_logs)}, ckpts={len(run_logs)*len(SAVE_EPOCHS)}, elapsed={receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
