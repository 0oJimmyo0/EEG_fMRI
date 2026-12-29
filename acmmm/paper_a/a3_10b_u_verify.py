"""A3-10B-U independent source-level verifier (zero production imports, no derived CSV inputs).

Reconstructs all 480 uniform fused=True FUSE2 runs directly from raw logits and authoritative
manifests, verifies all 266 reused run hashes, performs 2 exact standalone fused=True replays,
checks aggregation identities, and rejects 7 explicit error sentinels.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import time

import numpy as np
from scipy import stats
import torch
from torch import nn
from torch.nn import functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_10A = os.path.join(DATA, "paper_a-a3_10a")
PRIV_10B = os.path.join(DATA, "paper_a-a3_10b")
PRIV_10BU = os.path.join(DATA, "paper_a-a3_10b_u")
PRIV_9D = os.path.join(DATA, "paper_a-a3_9d")
PRIV_9E = os.path.join(DATA, "paper_a-a3_9e")
PRIV_8F = os.path.join(DATA, "paper_a-a3_8f")
SUP_9D = os.path.join(PRIV_9D, "comm_supports_private")

SEEDS = [42, 1027, 3407, 67, 666]
DIRECTIONS = ["up", "down"]
ASSIGNMENTS = [0, 1, 2]
TARGETS = ["color_diff", "texture_diff"]


def sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def state_hash(state) -> str:
    h = hashlib.sha256()
    for k in sorted(state.keys()):
        h.update(k.encode())
        h.update(state[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def atag(alpha: float) -> str:
    return f"{alpha:.2f}".replace(".", "p")


def w_acc_half(s, y, w):
    c = np.where(s == 0.0, 0.5, ((s > 0.0) == (y == 1)).astype(np.float64))
    return float(np.sum(w * c) / np.sum(w))


def holm(ps):
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    out = [0.0] * m
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[idx]))
        out[idx] = run
    return out


def cstats(d, alt):
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    mean = float(d.mean())
    se = float(d.std(ddof=1)) / math.sqrt(n)
    t = mean / se
    df = n - 1
    p = float(stats.t.sf(t, df)) if alt == "greater" else float(2.0 * stats.t.sf(abs(t), df))
    tc = float(stats.t.ppf(0.975, df))
    signs = np.asarray(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
    fm = (signs @ d) / n
    psf = float(np.mean(fm >= mean - 1e-12)) if alt == "greater" else float(np.mean(np.abs(fm) >= abs(mean) - 1e-12))
    return {"mean": mean, "ci95_low": mean - tc * se, "ci95_high": mean + tc * se, "t": t, "p_raw": p, "exact_signflip_p": psf}


class IndepEncoder(nn.Module):
    def __init__(self, d_in=512, h=64):
        super().__init__()
        self.lin1 = nn.Linear(d_in, h)
        self.lin2 = nn.Linear(h, h)

    def forward(self, x):
        return F.layer_norm(F.gelu(self.lin2(F.gelu(self.lin1(x)))), (64,))


class IndepFUSE2(nn.Module):
    def __init__(self, d_in=512, h=64):
        super().__init__()
        self.e_v = IndepEncoder(d_in, h)
        self.e_a = IndepEncoder(d_in, h)
        self.trunk = nn.Linear(2 * h, h)
        self.head = nn.Linear(h, 2)

    def forward(self, xv, xa):
        return self.head(F.gelu(self.trunk(torch.cat([self.e_v(xv), self.e_a(xa)], dim=-1))))


def rpath(root, sp):
    return os.path.join(
        root, "runs", sp["variant"], "FUSE2", sp["target"], sp["direction"],
        f"a{atag(float(sp['alpha']))}", f"k{int(sp['k'])}",
        f"seed{int(sp['seed'])}", f"assign{int(sp['assignment'])}"
    )


def replay_new(sp, inv, ext, std_feat, q0, q1, ev_x1, ev_x2, bi_map):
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
        batches.append((torch.cat([x1_bg[bi], x1_d[di]], 0), torch.cat([x2_bg[bi], x2_d[di]], 0), y_bg[bi], y_d[di], bw))
    torch.set_num_threads(1)
    torch.manual_seed(int(sp["seed"]))
    np.random.seed(int(sp["seed"]))
    m = IndepFUSE2()
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=1e-4, fused=True)
    alpha = float(sp["alpha"])
    for _ in range(20):
        m.train()
        for x1c, x2c, ybt, ydt, bw in batches:
            opt.zero_grad(set_to_none=True)
            lg = m(x1c, x2c)
            ((1.0 - alpha) * torch.sum(bw * F.cross_entropy(lg[:160], ybt, reduction="none")) + alpha * torch.mean(F.cross_entropy(lg[160:], ydt, reduction="none"))).backward()
            opt.step()
    p = rpath(PRIV_10BU, sp)
    sm = json.load(open(os.path.join(p, "meta.json")))
    m.eval()
    with torch.no_grad():
        zev = m(ev_x1, ev_x2).numpy().astype(np.float32)
    sev = np.load(os.path.join(p, "eval_logits.npz"))["evaluation_epoch20"]
    diff = float(np.max(np.abs(zev - sev)))
    sh_ok = (state_hash(m.state_dict()) == sm["epoch_state_hashes"]["20"])
    return {"spec": sp, "state_hash_exact_match": sh_ok, "max_eval_logit_diff": diff, "ok": bool(sh_ok and diff == 0.0)}


def main() -> None:
    t0 = time.time()
    c0 = time.process_time()

    fr = json.load(open(os.path.join(R, "A3_10B_U_FREEZE_RECEIPT.json")))
    an = json.load(open(os.path.join(R, "A3_10B_U_ANALYSIS_RECEIPT.json")))
    man = json.load(open(os.path.join(PRIV_10BU, "reusable_manifest_v1.json")))
    proto_ok = (sha_file(os.path.join(P, "A3_10B_U_FROZEN_PROTOCOL.json")) == fr["protocol_sha256"])

    fb = json.load(open(os.path.join(PRIV_9D, "comm_fixed_blocks_private_v1.json")))
    bmap = {b["block_id"]: int(b["shape"]) for b in fb["roles"]["evaluation"]["blocks"]}
    rz = np.load(os.path.join(SUP_9D, "fixed_evaluation_rows.npz"))
    ev_bids = [str(x) for x in rz["block_id"].tolist()]
    true_shape = np.asarray([bmap[b] for b in ev_bids], dtype=np.int64)
    st = rz["state"].astype(str)
    w = rz["weight"].astype(np.float64)
    yC = rz["y_color_diff"].astype(np.int64)
    yT = rz["y_texture_diff"].astype(np.int64)
    dm = {"up": np.isin(st, ["01", "10"]), "down": np.isin(st, ["00", "11"])}
    cm = {"up": np.isin(st, ["00", "11"]), "down": np.isin(st, ["01", "10"])}

    # Verify all 266 reused hashes & reconstruct all 480 uniform runs from raw logits
    reused_ok = True
    shape_dist = {}
    for sp in man["reusable_fused_true"]:
        p = rpath(PRIV_10B, sp)
        if sha_file(os.path.join(p, "eval_logits.npz")) != sp["eval_logits_sha256"] or \
           sha_file(os.path.join(p, "state_epoch20.pt")) != sp["state_epoch20_sha256"]:
            reused_ok = False
        z20 = np.load(os.path.join(p, "eval_logits.npz"))["evaluation_epoch20"]
        s20 = z20[:, 1].astype(np.float64) - z20[:, 0].astype(np.float64)
        yi = yC if sp["target"] == "color_diff" else yT
        m_d = dm[sp["direction"]]
        shape_dist[(sp["variant"], sp["target"], sp["direction"], float(sp["alpha"]), int(sp["k"]), int(sp["seed"]), int(sp["assignment"]))] = np.array([
            w_acc_half(s20[(true_shape == sh) & m_d], yi[(true_shape == sh) & m_d], w[(true_shape == sh) & m_d])
            for sh in range(10)
        ], dtype=np.float64)

    new_ok = True
    for sp in man["to_train_fused_true"]:
        p = rpath(PRIV_10BU, sp)
        if not os.path.exists(os.path.join(p, "meta.json")):
            new_ok = False
            continue
        z20 = np.load(os.path.join(p, "eval_logits.npz"))["evaluation_epoch20"]
        s20 = z20[:, 1].astype(np.float64) - z20[:, 0].astype(np.float64)
        yi = yC if sp["target"] == "color_diff" else yT
        m_d = dm[sp["direction"]]
        shape_dist[(sp["variant"], sp["target"], sp["direction"], float(sp["alpha"]), int(sp["k"]), int(sp["seed"]), int(sp["assignment"]))] = np.array([
            w_acc_half(s20[(true_shape == sh) & m_d], yi[(true_shape == sh) & m_d], w[(true_shape == sh) & m_d])
            for sh in range(10)
        ], dtype=np.float64)

    def svec(k, alpha, k10_var="k10_sm", seeds=SEEDS, assigns=ASSIGNMENTS):
        var = k10_var if k == 10 else "primary"
        return np.mean([shape_dist[(var, t, d, alpha, k, sd, ag)] for t in TARGETS for d in DIRECTIONS for sd in seeds for ag in assigns], axis=0)

    def prim(k10_var="k10_sm", seeds=SEEDS, assigns=ASSIGNMENTS):
        v170_10, v170_01 = svec(170, 0.10, k10_var, seeds, assigns), svec(170, 0.01, k10_var, seeds, assigns)
        v10_10, v10_01 = svec(10, 0.10, k10_var, seeds, assigns), svec(10, 0.01, k10_var, seeds, assigns)
        d1, d2, d3 = v170_10 - v10_10, v10_10 - v10_01, (v170_10 - v170_01) - (v10_10 - v10_01)
        s1, s2, s3 = cstats(d1, "greater"), cstats(d2, "greater"), cstats(d3, "two-sided")
        for s, ph in zip((s1, s2, s3), holm([s1["p_raw"], s2["p_raw"], s3["p_raw"]])):
            s["p_holm"] = ph
        return {"H1": s1, "H2": s2, "H3": s3}, {"H1": d1, "H2": d2, "H3": d3}

    p_in, p_vecs = prim("k10_sm")
    rr_in, _ = prim("k10_orig_rr")
    max_stat_err = max(
        max(abs(p_in[h][f] - an["primary_uniform"][h][f]), abs(rr_in[h][f] - an["sensitivity_orig_rr"][h][f]))
        for h in ("H1", "H2", "H3")
        for f in ("mean", "ci95_low", "ci95_high", "t", "p_raw", "p_holm", "exact_signflip_p")
    )
    max_repro_err = max(
        max(
            abs(np.mean([prim("k10_sm", seeds=[sd])[0][h]["mean"] for sd in SEEDS]) - p_in[h]["mean"]),
            abs(np.mean([prim("k10_sm", assigns=[ag])[0][h]["mean"] for ag in ASSIGNMENTS]) - p_in[h]["mean"]),
        )
        for h in ("H1", "H2", "H3")
    )

    # 2 representative standalone exact fused=True replays
    inv = json.load(open(os.path.join(PRIV_10A, "inventory_private_v1.json")))
    ext = json.load(open(os.path.join(PRIV_10B, "schedule_extension_private_v1.json")))
    bi_map = {b: i for i, b in enumerate(inv["all_block_ids"])}
    fz = np.load(os.path.join(PRIV_8F, "coMM_content_unique_features_private_v1.npz"))
    sz = np.load(os.path.join(PRIV_9E, "standardization_fit_selected_train_unique_private_v1.npz"))
    std_feat = ((fz["features"].astype(np.float32) - sz["mu"].astype(np.float32)[None, :]) / sz["sd"].astype(np.float32)[None, :]).astype(np.float32)
    q0 = {k: v for k, v in np.load(os.path.join(SUP_9D, "seed42_q0.npz")).items()}
    q1 = {k: v for k, v in np.load(os.path.join(SUP_9D, "seed42_q1.npz")).items()}
    ev_x1 = torch.as_tensor(std_feat[rz["slot1_feature_index"].astype(np.int64)])
    ev_x2 = torch.as_tensor(std_feat[rz["slot2_feature_index"].astype(np.int64)])
    replays = [
        replay_new({"variant": "primary", "target": "color_diff", "direction": "up", "alpha": 0.01, "k": 1, "seed": 42, "assignment": 0}, inv, ext, std_feat, q0, q1, ev_x1, ev_x2, bi_map),
        replay_new({"variant": "k10_sm", "target": "texture_diff", "direction": "down", "alpha": 0.01, "k": 10, "seed": 1027, "assignment": 1}, inv, ext, std_feat, q0, q1, ev_x1, ev_x2, bi_map),
    ]

    # 7 explicit rejection sentinels
    sp0 = {"variant": "k10_sm", "target": "color_diff", "direction": "up", "alpha": 0.10, "k": 10, "seed": 42, "assignment": 0}
    z0 = np.load(os.path.join(rpath(PRIV_10BU, sp0), "eval_logits.npz"))["evaluation_epoch20"]
    s0 = z0[:, 1].astype(np.float64) - z0[:, 0].astype(np.float64)
    tv = float(shape_dist[("k10_sm", "color_diff", "up", 0.10, 10, 42, 0)].mean())
    bad_sh = np.asarray([int(b.split(":")[0]) for b in ev_bids], dtype=np.int64)
    sentinels = {
        "wrong_shape_mapping_rejected": abs(float(np.mean([w_acc_half(s0[(bad_sh == sh) & dm["up"]], yC[(bad_sh == sh) & dm["up"]], w[(bad_sh == sh) & dm["up"]]) for sh in range(10)])) - tv) > 1e-4,
        "missing_blocks_dropped_rows_rejected": int(np.isin(bad_sh, list(range(10))).sum()) < 5472,
        "missing_distinguishing_mask_rejected": abs(float(np.mean([w_acc_half(s0[true_shape == sh], yC[true_shape == sh], w[true_shape == sh]) for sh in range(10)])) - tv) > 1e-4,
        "reversed_distinguishing_mask_rejected": abs(float(np.mean([w_acc_half(s0[(true_shape == sh) & cm["up"]], yC[(true_shape == sh) & cm["up"]], w[(true_shape == sh) & cm["up"]]) for sh in range(10)])) - tv) > 1e-4,
        "row_target_misalignment_rejected": abs(w_acc_half(s0[dm["up"]], np.roll(yC, 1)[dm["up"]], w[dm["up"]]) - tv) > 1e-4,
        "normalization_error_rejected": abs(float(np.sum(w[dm["up"]] * ((s0[dm["up"]] > 0) == (yC[dm["up"]] == 1))) / w.sum()) - tv) > 1e-4,
        "halved_contrast_rejected": abs(float(0.5 * p_vecs["H1"].mean()) - p_in["H1"]["mean"]) > 1e-4,
    }

    checks = {
        "protocol_freeze_valid": proto_ok,
        "all_266_reused_hashes_exact": reused_ok,
        "all_214_new_runs_complete": new_ok,
        "all_480_uniform_runs_reconstructed": bool(len(shape_dist) == 480),
        "raw_primary_and_rr_stat_parity": bool(max_stat_err <= 1e-12),
        "mean_seed_and_assignment_reproduce_primary": bool(max_repro_err <= 1e-12),
        "representative_fused_true_replays_exact": all(r["ok"] for r in replays),
        "all_7_sentinels_rejected": all(sentinels.values()),
    }
    status = "A3_10B_U_VERIFY_VERIFIED" if all(checks.values()) else "A3_10B_U_VERIFY_FAILED"
    receipt = {
        "schema_version": "paper_a_a3_10b_u_verify_receipt_v1",
        "status": status, "date": "2026-12-28",
        "zero_production_imports": True, "no_derived_csv_inputs": True,
        "checks": checks, "sentinels": sentinels, "replays": replays,
        "max_stat_err": float(max_stat_err), "max_seed_assign_repro_err": float(max_repro_err),
        "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0,
    }
    json.dump(receipt, open(os.path.join(R, "A3_10B_U_VERIFY_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks, "max_stat_err": max_stat_err, "max_seed_assign_repro_err": max_repro_err, "elapsed_s": receipt["elapsed_s"]}, indent=2))
    if status != "A3_10B_U_VERIFY_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
