"""A7-1B Steps 3–5 — Primary, Secondary, and Robustness Evaluation & Diagnosis.

Strictly separates FAMILY_A_B60P4, FAMILY_B_B60P4, and FAMILY_B_B62P2.
Empty cohorts = NA (never zero). Preserves repeated identities in B=5000
composition-clustered and paired-block sensitivity bootstraps with exact matched
point-estimate weighting.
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
A51C1 = os.path.join(DATA, "paper_a-a5_1c1")
A51C2 = os.path.join(DATA, "paper_a-a5_1c2")
A52A_CKPT = os.path.join(DATA, "paper_a-a5_2a", "checkpoints")
A71A_BUNDLE = os.path.join(DATA, "paper_a-a7_1a", "a7_1a_manifests_and_schedules_private.json")
OUT_PRIV = os.path.join(DATA, "paper_a-a7_1b")
CKPT_DIR = os.path.join(OUT_PRIV, "checkpoints")

SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = ["TB_R4_d0", "TB_R4_d1", "TB_R4_d2"]
PREDS = ["in|s", "of|s", "on|s", "wearing|o"]
UPDATES = [80, 160]
N_BOOT = 5000
BOOT_SEED = 20270101


class VQAHead(nn.Module):
    def __init__(self, mode: str, n_cls: int):
        super().__init__()
        self.mode = mode
        self.pv = nn.Linear(512, 512)
        self.lnv = nn.LayerNorm(512)
        self.pq = nn.Linear(512, 512)
        self.lnq = nn.LayerNorm(512)
        in_d = 1536
        self.cls = nn.Linear(in_d, n_cls)

    def forward(self, v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        hv = F.gelu(self.lnv(self.pv(v)))
        hq = F.gelu(self.lnq(self.pq(q)))
        return self.cls(torch.cat([hv, hq, hv * hq], dim=-1))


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


@torch.no_grad()
def eval_pairs_2x2(
    model: VQAHead,
    V_t: torch.Tensor,
    Q_t: torch.Tensor,
    vy: np.ndarray,
    qyi: np.ndarray,
    vn: np.ndarray,
    qni: np.ndarray,
    yes_idx: int,
    no_idx: int,
    device: torch.device,
) -> dict:
    vy_t = torch.from_numpy(vy).to(device)
    qyi_t = torch.from_numpy(qyi).to(device)
    vn_t = torch.from_numpy(vn).to(device)
    qni_t = torch.from_numpy(qni).to(device)
    L11 = model(V_t[vy_t], Q_t[qyi_t])
    L22 = model(V_t[vn_t], Q_t[qni_t])
    L12 = model(V_t[vy_t], Q_t[qni_t])
    L21 = model(V_t[vn_t], Q_t[qyi_t])
    d11 = (L11[:, yes_idx] - L11[:, no_idx]).cpu().numpy().astype(np.float64)
    d22 = (L22[:, yes_idx] - L22[:, no_idx]).cpu().numpy().astype(np.float64)
    d12 = (L12[:, yes_idx] - L12[:, no_idx]).cpu().numpy().astype(np.float64)
    d21 = (L21[:, yes_idx] - L21[:, no_idx]).cpu().numpy().astype(np.float64)
    p11 = L11.argmax(-1).cpu().numpy()
    p22 = L22.argmax(-1).cpu().numpy()
    p12 = L12.argmax(-1).cpu().numpy()
    p21 = L21.argmax(-1).cpu().numpy()
    orig_full = ((p11 == yes_idx) & (p22 == no_idx)).astype(np.float64)
    swap_full = ((p12 == yes_idx) & (p21 == no_idx)).astype(np.float64)
    orig_yn = ((d11 >= 0.0) & (d22 < 0.0)).astype(np.float64)
    swap_yn = ((d12 >= 0.0) & (d21 < 0.0)).astype(np.float64)
    V = (d11 + d12 - d21 - d22) / 4.0
    Q = (d11 + d21 - d12 - d22) / 4.0
    I = (d11 - d12 - d21 + d22) / 4.0
    R = (d11 - d22) / 2.0
    assert float(np.max(np.abs(R - (V + Q)))) <= 1e-5  # float32 forward
    return {
        "orig_full": orig_full, "swap_full": swap_full,
        "orig_yn": orig_yn, "swap_yn": swap_yn,
        "orig_comp": orig_yn * (1.0 - orig_full),
        "swap_comp": swap_yn * (1.0 - swap_full),
        "V": V, "Q": Q, "I": I, "R": R,
    }


def hierarchical_point_and_weights(items: list[dict]) -> tuple[float, np.ndarray, np.ndarray, dict]:
    """Compute exact hierarchical seed -> draw -> non-empty intervention mean and matched weights."""
    if not items:
        return float("nan"), np.array([]), np.array([]), {}
    by_sd_dk = collections.defaultdict(list)
    for idx, it in enumerate(items):
        by_sd_dk[(it["seed"], it["draw"])].append(idx)

    seed_vals = {}
    weights = np.zeros(len(items), dtype=np.float64)
    vals = np.array([it["val"] for it in items], dtype=np.float64)

    present_seeds = sorted({sd for sd, _ in by_sd_dk})
    for sd in present_seeds:
        draws = sorted({dk for s, dk in by_sd_dk if s == sd})
        d_vals = []
        for dk in draws:
            idxs = by_sd_dk[(sd, dk)]
            d_vals.append(float(np.mean(vals[idxs])))
            w = 1.0 / (len(present_seeds) * len(draws) * len(idxs))
            for i in idxs:
                weights[i] = w
        seed_vals[sd] = float(np.mean(d_vals))

    pt = float(np.mean([seed_vals[sd] for sd in present_seeds]))
    assert abs(float(np.sum(weights)) - 1.0) <= 1e-12
    assert abs(float(np.sum(weights * vals)) - pt) <= 1e-12
    return pt, vals, weights, seed_vals


def clustered_bootstrap(vals: np.ndarray, weights: np.ndarray, clusters: list[str], seed: int, n_boot: int = N_BOOT) -> tuple[float, float, int]:
    uniq = sorted(set(clusters))
    k = len(uniq)
    if k < 2 or len(vals) == 0:
        return float("nan"), float("nan"), k
    c2i = {c: i for i, c in enumerate(uniq)}
    cid = np.array([c2i[c] for c in clusters], dtype=np.int64)
    wsum = np.bincount(cid, weights=weights, minlength=k)
    wvsum = np.bincount(cid, weights=weights * vals, minlength=k)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, k, size=k)
        boots[b] = float(np.sum(wvsum[pick]) / np.sum(wsum[pick]))
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), k


def summarize_items(items: list[dict], boot_seed_offset: int = 0) -> dict:
    pt, vals, weights, seed_vals = hierarchical_point_and_weights(items)
    if not items:
        return {
            "point": float("nan"), "seed_sd": float("nan"), "seed_min": float("nan"), "seed_max": float("nan"),
            "pos": 0, "neg": 0, "tie": 0,
            "comp_ci95_lo": float("nan"), "comp_ci95_hi": float("nan"), "n_comp_clusters": 0,
            "block_ci95_lo": float("nan"), "block_ci95_hi": float("nan"), "n_block_clusters": 0,
            "seed_vals": {},
        }
    sv = np.array([seed_vals[s] for s in sorted(seed_vals)], dtype=np.float64)
    c_lo, c_hi, n_cc = clustered_bootstrap(vals, weights, [it["focal_comp"] for it in items], BOOT_SEED + boot_seed_offset)
    b_lo, b_hi, n_bc = clustered_bootstrap(vals, weights, [it["block_id"] for it in items], BOOT_SEED + 100000 + boot_seed_offset)
    return {
        "point": round(pt, 6),
        "seed_sd": round(float(np.std(sv, ddof=1)) if len(sv) > 1 else 0.0, 6),
        "seed_min": round(float(np.min(sv)), 6),
        "seed_max": round(float(np.max(sv)), 6),
        "pos": int(np.sum(sv > 1e-12)),
        "neg": int(np.sum(sv < -1e-12)),
        "tie": int(np.sum(np.abs(sv) <= 1e-12)),
        "comp_ci95_lo": round(c_lo, 6),
        "comp_ci95_hi": round(c_hi, 6),
        "n_comp_clusters": n_cc,
        "block_ci95_lo": round(b_lo, 6),
        "block_ci95_hi": round(b_hi, 6),
        "n_block_clusters": n_bc,
        "seed_vals": {str(k): round(v, 6) for k, v in sorted(seed_vals.items())},
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(R_DIR, exist_ok=True)
    print(f"A7-1B EVAL START: device={device}", flush=True)

    vocab = json.load(open(os.path.join(A51C2, "gqa_controlled_vocab_private.json")))
    v2i = {w: i for i, w in enumerate(vocab)}
    n_cls = len(vocab)
    yes_idx, no_idx = v2i["yes"], v2i["no"]

    img_idx = {str(x): i for i, x in enumerate(json.load(open(os.path.join(A51C1, "gqa_clip_image_ids_private.json"))))}
    q_idx = {s: i for i, s in enumerate(json.load(open(os.path.join(A51C1, "gqa_clip_norm_questions_index_private.json"))))}
    V_t = torch.from_numpy(np.load(os.path.join(A51C1, "gqa_clip_vitb16_images_fp16_private.npy")).astype(np.float32)).to(device)
    Q_t = torch.from_numpy(np.load(os.path.join(A51C1, "gqa_clip_vitb16_q_embs_fp16_private.npy")).astype(np.float32)).to(device)
    raw_q = json.load(open(TR_Q))
    bundle = json.load(open(A71A_BUNDLE))
    arm_by_id = {v["arm_id"]: v for v in bundle["unique_arms"].values()}

    # Index every unique pair needed across all interventions and substituted blocks
    pair_tuple_by_pk = {}
    def reg_pair(p_rec):
        q1, q2 = p_rec[0], p_rec[1]
        pk = f"{q1}__{q2}" if q1 < q2 else f"{q2}__{q1}"
        if pk not in pair_tuple_by_pk:
            a1 = norm_ans(raw_q[q1]["answer"])
            qy, qn = (q1, q2) if a1 == "yes" else (q2, q1)
            pair_tuple_by_pk[pk] = (
                img_idx[str(raw_q[qy]["imageId"])],
                q_idx[norm_q(raw_q[qy]["question"])],
                img_idx[str(raw_q[qn]["imageId"])],
                q_idx[norm_q(raw_q[qn]["question"])],
            )
        return pk

    # Collect which pairs each arm needs evaluated on (targets + its own substituted slots)
    arm_needed_pks = collections.defaultdict(set)
    seed_needed_pks = collections.defaultdict(set)
    families = [
        ("FAMILY_A_B60P4", bundle["family_a_interventions"], 60),
        ("FAMILY_B_B60P4", bundle["family_b_b60p4"], 60),
        ("FAMILY_B_B62P2", bundle["family_b_b62p2"], 62),
    ]
    for _fn, lst, core_n in families:
        for r in lst:
            sd = r["seed"]
            tpks = [reg_pair(pr) for pr in r["target_pairs"]]
            for pk in tpks:
                arm_needed_pks[r["local_arm_id"]].add(pk)
                arm_needed_pks[r["distant_arm_id"]].add(pk)
                seed_needed_pks[sd].add(pk)
            for aid in (r["local_arm_id"], r["distant_arm_id"]):
                for p_rec in arm_by_id[aid]["pairs"][core_n:]:
                    pk = reg_pair(p_rec)
                    arm_needed_pks[aid].add(pk)
                    seed_needed_pks[sd].add(pk)

    all_pks = sorted(pair_tuple_by_pk.keys())
    pk_to_pos = {pk: i for i, pk in enumerate(all_pks)}
    vy_all = np.array([pair_tuple_by_pk[pk][0] for pk in all_pks], dtype=np.int64)
    qyi_all = np.array([pair_tuple_by_pk[pk][1] for pk in all_pks], dtype=np.int64)
    vn_all = np.array([pair_tuple_by_pk[pk][2] for pk in all_pks], dtype=np.int64)
    qni_all = np.array([pair_tuple_by_pk[pk][3] for pk in all_pks], dtype=np.int64)
    print(f"Unique pairs indexed: {len(all_pks)}", flush=True)

    # Evaluate u0 and REPLAY128 on all_pks (tiny: 768 pairs!)
    METRICS = ["orig_full", "swap_full", "orig_yn", "swap_yn", "orig_comp", "swap_comp", "V", "Q", "I", "R"]
    u0_ev = {}
    rp_ev = {}
    model = VQAHead("MUL", n_cls).to(device)
    model.eval()

    for sd in SEEDS:
        st0 = torch.load(os.path.join(A51C2, "checkpoints", f"CONTROLLED__MUL__s{sd}__e10.pt"),
                         map_location=device, weights_only=True)
        model.load_state_dict(st0)
        u0_ev[sd] = eval_pairs_2x2(model, V_t, Q_t, vy_all, qyi_all, vn_all, qni_all, yes_idx, no_idx, device)
        for u in UPDATES:
            st_r = torch.load(os.path.join(A52A_CKPT, f"REPLAY128__s{sd}__u{u}.pt"),
                              map_location=device, weights_only=True)
            model.load_state_dict(st_r)
            rp_ev[(sd, u)] = eval_pairs_2x2(model, V_t, Q_t, vy_all, qyi_all, vn_all, qni_all, yes_idx, no_idx, device)

    # Evaluate ALL 1,796 trained arms at u80 and u160 on ONLY their needed pairs
    arm_ev = {}  # (arm_id, u) -> {pk: {m: float}}
    all_aids = sorted(arm_needed_pks.keys())
    for ai, aid in enumerate(all_aids):
        pks_list = sorted(arm_needed_pks[aid])
        idxs = np.array([pk_to_pos[pk] for pk in pks_list], dtype=np.int64)
        for u in UPDATES:
            st = torch.load(os.path.join(CKPT_DIR, f"{aid}__u{u}.pt"), map_location=device, weights_only=True)
            model.load_state_dict(st)
            res = eval_pairs_2x2(model, V_t, Q_t, vy_all[idxs], qyi_all[idxs], vn_all[idxs], qni_all[idxs], yes_idx, no_idx, device)
            arm_ev[(aid, u)] = res
            arm_ev[(aid, u)]["_pos"] = {pk: i for i, pk in enumerate(pks_list)}
        if (ai + 1) % 300 == 0 or (ai + 1) == len(all_aids):
            print(f"  evaluated {ai + 1}/{len(all_aids)} unique arms ({time.time() - t0:.1f}s)", flush=True)

    # Helper to pull metric for (aid, u, pk)
    def gm(aid: str, u: int, pk: str, m: str) -> float:
        d = arm_ev[(aid, u)]
        return float(d[m][d["_pos"][pk]])

    def g0(sd: int, pk: str, m: str) -> float:
        return float(u0_ev[sd][m][pk_to_pos[pk]])

    def gr(sd: int, u: int, pk: str, m: str) -> float:
        return float(rp_ev[(sd, u)][m][pk_to_pos[pk]])

    # ------------------------------------------------------------------
    # Build intervention-level table for ALL 3 families x 2 updates
    # ------------------------------------------------------------------
    primary_rows = []
    trans_rows = []
    caut_rows = []
    acq_rows = []
    rob_rows = []
    dep_rows = []

    WORDINGS = ["orig_full", "orig_yn", "swap_full", "swap_yn"]
    COHORTS = ["INIT_FAIL", "INIT_MAST", "ALL", "JOINT_FAIL", "JOINT_MAST"]

    def cohort_pks(r: dict, cname: str) -> list[str]:
        sd = r["seed"]
        tpks = r["target_pair_keys"]
        if cname == "ALL":
            return tpks
        if cname == "INIT_FAIL":
            return [pk for pk in tpks if g0(sd, pk, "orig_full") < 0.5]
        if cname == "INIT_MAST":
            return [pk for pk in tpks if g0(sd, pk, "orig_full") > 0.5]
        if cname == "JOINT_FAIL":
            return [pk for pk in tpks if g0(sd, pk, "orig_full") < 0.5 and g0(sd, pk, "swap_full") < 0.5]
        if cname == "JOINT_MAST":
            return [pk for pk in tpks if g0(sd, pk, "orig_full") > 0.5 and g0(sd, pk, "swap_full") > 0.5]
        raise ValueError(cname)

    seed_primary_summary = {}

    for fi, (fname, lst, core_n) in enumerate(families):
        # Dependence stats
        tgt_occ = collections.Counter(pk for r in lst for pk in r["target_pair_keys"])
        arm_occ = collections.Counter()
        for r in lst:
            arm_occ[r["local_arm_id"]] += 1
            arm_occ[r["distant_arm_id"]] += 1
        dep_rows.append({
            "family": fname,
            "n_interventions": len(lst),
            "n_unique_target_pair_instances": len(tgt_occ),
            "mean_target_repeats": round(float(np.mean(list(tgt_occ.values()))), 3),
            "max_target_repeats": max(tgt_occ.values()),
            "n_unique_arms": len(arm_occ),
            "mean_arm_reuse": round(float(np.mean(list(arm_occ.values()))), 3),
            "max_arm_reuse": max(arm_occ.values()),
        })

        for u in UPDATES:
            # 1. Primary & Cohorts across all 4 wordings
            for ci, cn in enumerate(COHORTS):
                for wi, wname in enumerate(WORDINGS):
                    items_ld, items_loc, items_dist, items_rep, items_lr, items_dr = [], [], [], [], [], []
                    n_empty = 0
                    tot_tgts = 0
                    for r in lst:
                        cpks = cohort_pks(r, cn)
                        if not cpks:
                            n_empty += 1
                            continue
                        tot_tgts += len(cpks)
                        sd, dk = r["seed"], r["draw"]
                        blk = "__".join(sorted([r["focal_comp"], r["alt_comp"]]))
                        base_meta = {"seed": sd, "draw": dk, "focal_comp": r["focal_comp"], "block_id": blk}
                        lv = float(np.mean([gm(r["local_arm_id"], u, pk, wname) for pk in cpks]))
                        dv = float(np.mean([gm(r["distant_arm_id"], u, pk, wname) for pk in cpks]))
                        rv = float(np.mean([gr(sd, u, pk, wname) for pk in cpks]))
                        items_loc.append({**base_meta, "val": lv})
                        items_dist.append({**base_meta, "val": dv})
                        items_rep.append({**base_meta, "val": rv})
                        items_ld.append({**base_meta, "val": lv - dv})
                        items_lr.append({**base_meta, "val": lv - rv})
                        items_dr.append({**base_meta, "val": dv - rv})
                    sld = summarize_items(items_ld, boot_seed_offset=fi * 10000 + u * 10 + ci * 100 + wi)
                    slr = summarize_items(items_lr, boot_seed_offset=fi * 10000 + u * 10 + ci * 100 + wi + 50)
                    sdr = summarize_items(items_dr, boot_seed_offset=fi * 10000 + u * 10 + ci * 100 + wi + 70)
                    sloc = summarize_items(items_loc, boot_seed_offset=fi * 10000 + u * 10 + ci * 100 + wi + 80)
                    sdist = summarize_items(items_dist, boot_seed_offset=fi * 10000 + u * 10 + ci * 100 + wi + 90)
                    srep = summarize_items(items_rep, boot_seed_offset=fi * 10000 + u * 10 + ci * 100 + wi + 95)
                    row = {
                        "family": fname, "update": u, "cohort": cn, "wording": wname,
                        "n_interventions": len(lst), "n_nonempty": len(items_ld), "n_empty_na": n_empty, "n_targets": tot_tgts,
                        "local_mean": sloc["point"], "distant_mean": sdist["point"], "replay_mean": srep["point"],
                        "ld_mean": sld["point"], "ld_seed_sd": sld["seed_sd"], "ld_seed_min": sld["seed_min"], "ld_seed_max": sld["seed_max"],
                        "ld_pos": sld["pos"], "ld_neg": sld["neg"], "ld_tie": sld["tie"],
                        "ld_comp_ci95_lo": sld["comp_ci95_lo"], "ld_comp_ci95_hi": sld["comp_ci95_hi"], "n_comp_clusters": sld["n_comp_clusters"],
                        "ld_block_ci95_lo": sld["block_ci95_lo"], "ld_block_ci95_hi": sld["block_ci95_hi"], "n_block_clusters": sld["n_block_clusters"],
                        "lr_mean": slr["point"], "dr_mean": sdr["point"],
                    }
                    primary_rows.append(row)
                    if fname == "FAMILY_A_B60P4" and u == 80 and cn == "INIT_FAIL" and wname == "orig_full":
                        seed_primary_summary = sld
                    elif fname == "FAMILY_A_B60P4" and u == 160 and cn == "INIT_FAIL" and wname == "orig_full":
                        pass

            # 2. Transitions & V/Q/I/Wording-DiD (on ALL and INIT_FAIL)
            for cn in ("ALL", "INIT_FAIL", "INIT_MAST"):
                t_items = []
                for role in ("local", "distant", "replay"):
                    rep_tot = reg_tot = ret_tot = pf_tot = n_tot = 0
                    for r in lst:
                        cpks = cohort_pks(r, cn)
                        sd = r["seed"]
                        for pk in cpks:
                            b0 = g0(sd, pk, "orig_full") > 0.5
                            if role == "local":
                                b1 = gm(r["local_arm_id"], u, pk, "orig_full") > 0.5
                            elif role == "distant":
                                b1 = gm(r["distant_arm_id"], u, pk, "orig_full") > 0.5
                            else:
                                b1 = gr(sd, u, pk, "orig_full") > 0.5
                            if (not b0) and b1: rep_tot += 1
                            elif b0 and (not b1): reg_tot += 1
                            elif b0 and b1: ret_tot += 1
                            else: pf_tot += 1
                            n_tot += 1
                    assert rep_tot + reg_tot + ret_tot + pf_tot == n_tot
                    trans_rows.append({
                        "family": fname, "update": u, "cohort": cn, "role": role,
                        "n_target_evals": n_tot, "repaired": rep_tot, "regressed": reg_tot,
                        "retained": ret_tot, "persist_fail": pf_tot,
                        "net_rate": round((rep_tot - reg_tot) / n_tot, 6) if n_tot else float("nan"),
                    })

                # V / Q / I / R / comp / wording_did (local - distant)
                for m in ("V", "Q", "I", "R", "orig_comp", "swap_comp", "wording_did"):
                    items = []
                    for r in lst:
                        cpks = cohort_pks(r, cn)
                        if not cpks:
                            continue
                        sd, dk = r["seed"], r["draw"]
                        blk = "__".join(sorted([r["focal_comp"], r["alt_comp"]]))
                        if m == "wording_did":
                            val = float(np.mean([
                                (gm(r["local_arm_id"], u, pk, "orig_full") - gm(r["distant_arm_id"], u, pk, "orig_full"))
                                - (gm(r["local_arm_id"], u, pk, "swap_full") - gm(r["distant_arm_id"], u, pk, "swap_full"))
                                for pk in cpks
                            ]))
                        else:
                            val = float(np.mean([gm(r["local_arm_id"], u, pk, m) - gm(r["distant_arm_id"], u, pk, m) for pk in cpks]))
                        items.append({"seed": sd, "draw": dk, "focal_comp": r["focal_comp"], "block_id": blk, "val": val})
                    sm = summarize_items(items, boot_seed_offset=fi * 5000 + u)
                    trans_rows.append({
                        "family": fname, "update": u, "cohort": cn, "role": f"ld_{m}",
                        "n_target_evals": sum(len(cohort_pks(r, cn)) for r in lst),
                        "repaired": "", "regressed": "", "retained": "", "persist_fail": "",
                        "net_rate": sm["point"],
                    })

            # 3. Caution-free wording sensitivity (INIT_FAIL, orig_full & swap_full)
            for filt_name in ("ALL_TARGETS", "NO_CAUTION_TOKENS", "VALID_DIFF_INTERROGATIVE"):
                for wname in ("orig_full", "swap_full"):
                    items = []
                    tot_t = 0
                    for r in lst:
                        wm = {m["pk"]: m for m in r["target_wording_meta"]}
                        cpks = cohort_pks(r, "INIT_FAIL")
                        if filt_name == "NO_CAUTION_TOKENS":
                            cpks = [pk for pk in cpks if not wm[pk]["caution_present"]]
                        elif filt_name == "VALID_DIFF_INTERROGATIVE":
                            cpks = [pk for pk in cpks if wm[pk]["swap_eligibility"] == "VALID_DIFF_INTERROGATIVE"]
                        if not cpks:
                            continue
                        tot_t += len(cpks)
                        blk = "__".join(sorted([r["focal_comp"], r["alt_comp"]]))
                        lv = float(np.mean([gm(r["local_arm_id"], u, pk, wname) for pk in cpks]))
                        dv = float(np.mean([gm(r["distant_arm_id"], u, pk, wname) for pk in cpks]))
                        items.append({"seed": r["seed"], "draw": r["draw"], "focal_comp": r["focal_comp"], "block_id": blk, "val": lv - dv})
                    sm = summarize_items(items, boot_seed_offset=fi * 3000 + u)
                    caut_rows.append({
                        "family": fname, "update": u, "filter": filt_name, "wording": wname,
                        "n_nonempty": len(items), "n_targets": tot_t,
                        "ld_mean": sm["point"], "ld_seed_sd": sm["seed_sd"],
                        "ld_pos": sm["pos"], "ld_neg": sm["neg"],
                        "ci95_lo": sm["comp_ci95_lo"], "ci95_hi": sm["comp_ci95_hi"],
                    })

            # 4. Substituted-example acquisition (strictly separate from held-out transfer)
            for role, id_key in (("local", "local_arm_id"), ("distant", "distant_arm_id")):
                all_a, fail_a, mast_a = [], [], []
                for r in lst:
                    sd = r["seed"]
                    aid = r[id_key]
                    sub_pks = [f"{p[0]}__{p[1]}" if p[0] < p[1] else f"{p[1]}__{p[0]}" for p in arm_by_id[aid]["pairs"][core_n:]]
                    vals_all = [gm(aid, u, pk, "orig_full") for pk in sub_pks]
                    vals_f = [gm(aid, u, pk, "orig_full") for pk in sub_pks if g0(sd, pk, "orig_full") < 0.5]
                    vals_m = [gm(aid, u, pk, "orig_full") for pk in sub_pks if g0(sd, pk, "orig_full") > 0.5]
                    all_a.extend(vals_all)
                    fail_a.extend(vals_f)
                    mast_a.extend(vals_m)
                acq_rows.append({
                    "family": fname, "update": u, "role": role,
                    "n_sub_evals": len(all_a), "sub_all_acc": round(float(np.mean(all_a)), 6),
                    "n_sub_init_fail": len(fail_a), "sub_init_fail_acc": round(float(np.mean(fail_a)), 6) if fail_a else float("nan"),
                    "n_sub_init_mast": len(mast_a), "sub_init_mast_acc": round(float(np.mean(mast_a)), 6) if mast_a else float("nan"),
                })

            # 5. Robustness (Family A primary u80 + Family B u80)
            if u == 80:
                def add_rob(strat: str, label: str, sub_lst: list[dict]):
                    items = []
                    for r in sub_lst:
                        cpks = cohort_pks(r, "INIT_FAIL")
                        if not cpks:
                            continue
                        blk = "__".join(sorted([r["focal_comp"], r["alt_comp"]]))
                        lv = float(np.mean([gm(r["local_arm_id"], u, pk, "orig_full") for pk in cpks]))
                        dv = float(np.mean([gm(r["distant_arm_id"], u, pk, "orig_full") for pk in cpks]))
                        items.append({"seed": r["seed"], "draw": r["draw"], "focal_comp": r["focal_comp"], "block_id": blk, "val": lv - dv})
                    sm = summarize_items(items, boot_seed_offset=fi * 2000)
                    rob_rows.append({
                        "family": fname, "update": u, "strat": strat, "group": label,
                        "n_interventions": len(sub_lst), "n_nonempty": len(items),
                        "ld_mean": sm["point"], "ld_seed_sd": sm["seed_sd"],
                        "pos": sm["pos"], "neg": sm["neg"],
                        "ci95_lo": sm["comp_ci95_lo"], "ci95_hi": sm["comp_ci95_hi"],
                    })

                for pr in PREDS:
                    add_rob("by_predicate", pr, [r for r in lst if r["predicate"] == pr])
                    add_rob("lopo_drop", pr, [r for r in lst if r["predicate"] != pr])
                for dk in DRAWS:
                    add_rob("by_draw", dk, [r for r in lst if r["draw"] == dk])
                if fname == "FAMILY_A_B60P4":
                    for rot in (0, 1):
                        add_rob("by_rotation", f"r{rot}", [r for r in lst if r["focal_rotation"] == rot])
                for sd in SEEDS:
                    add_rob("by_seed", f"s{sd}", [r for r in lst if r["seed"] == sd])
                # Matching-quality stratification
                for mk in ("mean_q_word_len_diff", "mean_prog_depth_diff", "lead_interrogative_tv", "caution_rate_diff"):
                    add_rob("match_quality", f"{mk}==0", [r for r in lst if r["match_balance"][mk] <= 1e-12])
                    add_rob("match_quality", f"{mk}>0", [r for r in lst if r["match_balance"][mk] > 1e-12])

    def wcsv(name: str, rows: list[dict]) -> str:
        path = os.path.join(P, name)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        return sha256_file(path)

    csv_shas = {
        "A7_1B_PRIMARY_AND_COHORTS.csv": wcsv("A7_1B_PRIMARY_AND_COHORTS.csv", primary_rows),
        "A7_1B_TRANSITIONS_AND_DECOMP.csv": wcsv("A7_1B_TRANSITIONS_AND_DECOMP.csv", trans_rows),
        "A7_1B_CAUTION_SENSITIVITY.csv": wcsv("A7_1B_CAUTION_SENSITIVITY.csv", caut_rows),
        "A7_1B_ACQUISITION.csv": wcsv("A7_1B_ACQUISITION.csv", acq_rows),
        "A7_1B_ROBUSTNESS.csv": wcsv("A7_1B_ROBUSTNESS.csv", rob_rows),
        "A7_1B_DEPENDENCE_STATS.csv": wcsv("A7_1B_DEPENDENCE_STATS.csv", dep_rows),
    }

    receipt = {
        "schema_version": "paper_a_a7_1b_eval_receipt_v1",
        "stage": "A7-1B",
        "date": "2027-01-01",
        "status": "A7_1B_EVAL_COMPLETE",
        "generated_by": "acmmm/paper_a/a7_1b_eval.py",
        "script_sha256": sha256_file(__file__),
        "primary_family_a_u80_init_fail_orig_full": seed_primary_summary,
        "public_csv_sha256": csv_shas,
        "n_boot": N_BOOT,
        "boot_seed": BOOT_SEED,
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(R_DIR, "A7_1B_EVAL_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"A7_1B_EVAL_COMPLETE: primary={seed_primary_summary}, elapsed={receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
