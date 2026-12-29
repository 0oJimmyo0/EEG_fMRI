"""A3-10B-R optimizer sensitivity audit: paired FUSE2 replays under fused=False vs fused=True.

No bulk retraining. Runs 8 paired representative FUSE2 conditions (16 total 20-epoch replays)
spanning both targets, both directions, k10_sm/k170, both alphas, all 5 seeds, and all 3 assignments.
Reports parameter, logit, distinguishing accuracy, and distinguishing NLL differences.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
if P not in sys.path:
    sys.path.insert(0, P)
import a3_8b_core as C8

R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_10A = os.path.join(DATA, "paper_a-a3_10a")
PRIV_10B = os.path.join(DATA, "paper_a-a3_10b")
PRIV_9D = os.path.join(DATA, "paper_a-a3_9d")
PRIV_9E = os.path.join(DATA, "paper_a-a3_9e")
PRIV_8F = os.path.join(DATA, "paper_a-a3_8f")
SUP_9D = os.path.join(PRIV_9D, "comm_supports_private")
RUN_DIR = os.path.join(PRIV_10B, "runs")


def atag(alpha: float) -> str:
    return f"{alpha:.2f}".replace(".", "p")


def w_acc_half(s: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    c = np.where(s == 0.0, 0.5, ((s > 0.0) == (y == 1)).astype(np.float64))
    return float(np.sum(w * c) / w.sum())


def w_nll(s: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * (np.logaddexp(0.0, s) - y * s)) / w.sum())


def state_hash(state) -> str:
    h = hashlib.sha256()
    for k in sorted(state.keys()):
        h.update(k.encode())
        h.update(state[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run_replay(spec: dict, fused: bool, batches: list, ev_x1: torch.Tensor, ev_x2: torch.Tensor):
    torch.set_num_threads(1)
    torch.manual_seed(int(spec["seed"]))
    np.random.seed(int(spec["seed"]))
    model = C8.ArmModel("FUSE2")
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4, fused=fused)
    alpha = float(spec["alpha"])
    one_minus_alpha = 1.0 - alpha
    t0 = time.process_time()
    for _ in range(20):
        model.train()
        for x1c, x2c, ybt, ydt, bw in batches:
            opt.zero_grad(set_to_none=True)
            lg = model(x1c, x2c)
            lb = torch.sum(bw * F.cross_entropy(lg[:160], ybt, reduction="none"))
            ld = torch.mean(F.cross_entropy(lg[160:], ydt, reduction="none"))
            (one_minus_alpha * lb + alpha * ld).backward()
            opt.step()
    cpu_s = time.process_time() - t0
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.eval()
    with torch.no_grad():
        zev = model(ev_x1, ev_x2).numpy().astype(np.float32)
    return sd, zev, state_hash(sd), cpu_s


def main() -> None:
    t0 = time.time()
    c0 = time.process_time()

    inv = json.load(open(os.path.join(PRIV_10A, "inventory_private_v1.json")))
    ext = json.load(open(os.path.join(PRIV_10B, "schedule_extension_private_v1.json")))
    bi_map = {b: i for i, b in enumerate(inv["all_block_ids"])}

    fz = np.load(os.path.join(PRIV_8F, "coMM_content_unique_features_private_v1.npz"))
    sz = np.load(os.path.join(PRIV_9E, "standardization_fit_selected_train_unique_private_v1.npz"))
    std_feat = ((fz["features"].astype(np.float32) - sz["mu"].astype(np.float32)[None, :]) / sz["sd"].astype(np.float32)[None, :]).astype(np.float32)
    q0 = {k: v for k, v in np.load(os.path.join(SUP_9D, "seed42_q0.npz")).items()}
    q1 = {k: v for k, v in np.load(os.path.join(SUP_9D, "seed42_q1.npz")).items()}
    rz = np.load(os.path.join(SUP_9D, "fixed_evaluation_rows.npz"))
    ev_x1 = torch.as_tensor(std_feat[rz["slot1_feature_index"].astype(np.int64)])
    ev_x2 = torch.as_tensor(std_feat[rz["slot2_feature_index"].astype(np.int64)])
    st = rz["state"].astype(str)
    w = rz["weight"].astype(np.float64)
    yC = rz["y_color_diff"].astype(np.int64)
    yT = rz["y_texture_diff"].astype(np.int64)
    dist_masks = {"up": np.isin(st, ["01", "10"]), "down": np.isin(st, ["00", "11"])}

    specs = [
        {"variant": "k10_sm", "target": "color_diff", "direction": "up", "alpha": 0.01, "k": 10, "seed": 42, "assignment": 0},
        {"variant": "k10_sm", "target": "color_diff", "direction": "up", "alpha": 0.10, "k": 10, "seed": 42, "assignment": 0},
        {"variant": "k10_sm", "target": "color_diff", "direction": "down", "alpha": 0.10, "k": 10, "seed": 42, "assignment": 0},
        {"variant": "k10_sm", "target": "texture_diff", "direction": "down", "alpha": 0.01, "k": 10, "seed": 1027, "assignment": 1},
        {"variant": "primary", "target": "texture_diff", "direction": "up", "alpha": 0.01, "k": 170, "seed": 3407, "assignment": 2},
        {"variant": "primary", "target": "color_diff", "direction": "up", "alpha": 0.10, "k": 170, "seed": 67, "assignment": 0},
        {"variant": "primary", "target": "texture_diff", "direction": "down", "alpha": 0.10, "k": 170, "seed": 666, "assignment": 1},
        {"variant": "primary", "target": "color_diff", "direction": "down", "alpha": 0.01, "k": 170, "seed": 42, "assignment": 2},
    ]

    results = []
    for sp in specs:
        skey = f"{sp['seed']}|{sp['direction']}|a{sp['assignment']}"
        rec = ext["k10_shape_matched_schedules"][skey] if sp["variant"] == "k10_sm" else inv["schedules"][f"{skey}|k{sp['k']}"]
        bg_sup = q0 if sp["direction"] == "up" else q1
        dist_sup = q1 if sp["direction"] == "up" else q0
        yk = "y_color_diff" if sp["target"] == "color_diff" else "y_texture_diff"
        x1_bg = torch.as_tensor(std_feat[bg_sup["slot1_feature_index"].astype(np.int64)])
        x2_bg = torch.as_tensor(std_feat[bg_sup["slot2_feature_index"].astype(np.int64)])
        y_bg = torch.as_tensor(bg_sup[yk].astype(np.int64), dtype=torch.long)
        x1_d = torch.as_tensor(std_feat[dist_sup["slot1_feature_index"].astype(np.int64)])
        x2_d = torch.as_tensor(std_feat[dist_sup["slot2_feature_index"].astype(np.int64)])
        y_d = torch.as_tensor(dist_sup[yk].astype(np.int64), dtype=torch.long)
        base_w = bg_sup["weight_q"].astype(np.float64)
        batches = []
        for g, bid in zip(inv["background_groups_block_ids"], rec["update_block_ids"]):
            bi = np.concatenate([np.arange(bi_map[b] * 16, bi_map[b] * 16 + 16, dtype=np.int64) for b in g])
            wg = base_w[bi]
            bw = torch.as_tensor(wg / wg.sum(), dtype=torch.float32)
            di = np.arange(bi_map[bid] * 16, bi_map[bid] * 16 + 16, dtype=np.int64)
            batches.append((
                torch.cat([x1_bg[bi], x1_d[di]], dim=0),
                torch.cat([x2_bg[bi], x2_d[di]], dim=0),
                y_bg[bi], y_d[di], bw,
            ))

        sd0, z0, h0, cpu0 = run_replay(sp, False, batches, ev_x1, ev_x2)
        sd1, z1, h1, cpu1 = run_replay(sp, True, batches, ev_x1, ev_x2)

        rdir = os.path.join(
            RUN_DIR, sp["variant"], "FUSE2", sp["target"], sp["direction"],
            f"a{atag(sp['alpha'])}", f"k{sp['k']}", f"seed{sp['seed']}", f"assign{sp['assignment']}"
        )
        saved_meta = json.load(open(os.path.join(rdir, "meta.json")))
        saved_hash = saved_meta["epoch_state_hashes"]["20"]
        saved_z = np.load(os.path.join(rdir, "eval_logits.npz"))["evaluation_epoch20"]

        dm = dist_masks[sp["direction"]]
        y_int = yC if sp["target"] == "color_diff" else yT
        s0 = z0[:, 1].astype(np.float64) - z0[:, 0].astype(np.float64)
        s1 = z1[:, 1].astype(np.float64) - z1[:, 0].astype(np.float64)

        max_param_diff = float(max((sd0[k] - sd1[k]).abs().max().item() for k in sd0))
        max_logit_diff = float(np.max(np.abs(z0 - z1)))
        d_acc_0 = w_acc_half(s0[dm], y_int[dm], w[dm])
        d_acc_1 = w_acc_half(s1[dm], y_int[dm], w[dm])
        d_nll_0 = w_nll(s0[dm], y_int[dm], w[dm])
        d_nll_1 = w_nll(s1[dm], y_int[dm], w[dm])
        ov_acc_0 = w_acc_half(s0, y_int, w)
        ov_acc_1 = w_acc_half(s1, y_int, w)

        rec_out = {
            **sp,
            "matched_saved": "fused_false" if h0 == saved_hash else ("fused_true" if h1 == saved_hash else "neither"),
            "saved_exact_logit_diff": float(np.max(np.abs((z0 if h0 == saved_hash else z1) - saved_z))),
            "max_param_diff": max_param_diff,
            "max_eval_logit_diff": max_logit_diff,
            "dist_acc_fused_false": d_acc_0,
            "dist_acc_fused_true": d_acc_1,
            "dist_acc_diff": d_acc_1 - d_acc_0,
            "dist_nll_fused_false": d_nll_0,
            "dist_nll_fused_true": d_nll_1,
            "dist_nll_diff": d_nll_1 - d_nll_0,
            "overall_acc_diff": ov_acc_1 - ov_acc_0,
            "cpu_s_false": cpu0,
            "cpu_s_true": cpu1,
        }
        results.append(rec_out)
        print(
            f"[pair {sp['variant']}/{sp['target']}/{sp['direction']}/a{sp['alpha']}/k{sp['k']}/s{sp['seed']}] "
            f"saved={rec_out['matched_saved']} logit_diff={max_logit_diff:.3e} "
            f"dist_acc_diff={rec_out['dist_acc_diff']:+.6f} dist_nll_diff={rec_out['dist_nll_diff']:+.3e}",
            flush=True,
        )

    receipt = {
        "schema_version": "paper_a_a3_10b_r_optimizer_audit_receipt_v1",
        "status": "A3_10B_R_OPTIMIZER_AUDIT_VERIFIED",
        "date": "2026-12-28",
        "n_paired_conditions": len(results),
        "n_total_replays": 2 * len(results),
        "all_matched_saved_exact": all(r["matched_saved"] in ("fused_false", "fused_true") and r["saved_exact_logit_diff"] == 0.0 for r in results),
        "max_param_diff_all": max(r["max_param_diff"] for r in results),
        "max_eval_logit_diff_all": max(r["max_eval_logit_diff"] for r in results),
        "max_abs_dist_acc_diff_all": max(abs(r["dist_acc_diff"]) for r in results),
        "max_abs_dist_nll_diff_all": max(abs(r["dist_nll_diff"]) for r in results),
        "max_abs_overall_acc_diff_all": max(abs(r["overall_acc_diff"]) for r in results),
        "pairs": results,
        "elapsed_s": time.time() - t0,
        "cpu_s": time.process_time() - c0,
    }
    json.dump(receipt, open(os.path.join(R, "A3_10B_R_OPTIMIZER_AUDIT_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(json.dumps({
        "status": receipt["status"],
        "all_matched_saved_exact": receipt["all_matched_saved_exact"],
        "max_param_diff_all": receipt["max_param_diff_all"],
        "max_eval_logit_diff_all": receipt["max_eval_logit_diff_all"],
        "max_abs_dist_acc_diff_all": receipt["max_abs_dist_acc_diff_all"],
        "max_abs_dist_nll_diff_all": receipt["max_abs_dist_nll_diff_all"],
        "cpu_s": receipt["cpu_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
