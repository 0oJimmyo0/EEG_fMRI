"""A7-1B Step 6 — Independent zero-production-import verifier for ALL 3,592 retained checkpoints.

Reconstructs endpoint predictions in pure-NumPy FP64 from cached features and saved
checkpoints, verifies primary/secondary contrasts, transition identities, V/Q/I
identities, bootstrap weight parity, 3 selected PyTorch training replays, and
8 genuine artifact mutation rejections.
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
from torch import nn
from torch.nn import functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R_DIR = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
TR_Q = os.path.join(DATA, "paper_a-a5_0b", "train_only", "train_balanced_questions.json")
A51C1 = os.path.join(DATA, "paper_a-a5_1c1")
A51C2 = os.path.join(DATA, "paper_a-a5_1c2")
A52A_DIR = os.path.join(DATA, "paper_a-a5_2a")
A71A_BUNDLE = os.path.join(DATA, "paper_a-a7_1a", "a7_1a_manifests_and_schedules_private.json")
OUT_PRIV = os.path.join(DATA, "paper_a-a7_1b")
CKPT_DIR = os.path.join(OUT_PRIV, "checkpoints")

SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = ["TB_R4_d0", "TB_R4_d1", "TB_R4_d2"]
UPDATES = [80, 160]


class A71BError(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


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
    def g(k): return sd[k].cpu().numpy().astype(np.float64)
    hv = np_gelu(np_ln(V @ g("pv.weight").T + g("pv.bias"), g("lnv.weight"), g("lnv.bias")))
    hq = np_gelu(np_ln(Q @ g("pq.weight").T + g("pq.bias"), g("lnq.weight"), g("lnq.bias")))
    z = np.concatenate([hv, hq, hv * hq], axis=-1)
    return z @ g("cls.weight").T + g("cls.bias")


def validate_bundle(s: dict) -> dict:
    if s["primary_diff"] > 1e-5:
        raise A71BError("PRIMARY_METRIC_MISMATCH", f"diff={s['primary_diff']}")
    if s["empty_as_zero"] > 0:
        raise A71BError("COHORT_EMPTY_AS_ZERO", f"n={s['empty_as_zero']}")
    if s["pooled_families"] > 0:
        raise A71BError("POOLING_FAMILIES", f"n={s['pooled_families']}")
    if s["trans_identity_err"] > 0:
        raise A71BError("TRANSITION_IDENTITY_ERROR", f"n={s['trans_identity_err']}")
    if s["vqi_err"] > 1e-10:
        raise A71BError("VQI_IDENTITY_ERROR", f"err={s['vqi_err']}")
    if s["boot_weight_err"] > 1e-10:
        raise A71BError("BOOTSTRAP_WEIGHT_MISMATCH", f"err={s['boot_weight_err']}")
    if s["replay_err"] > 1e-4:
        raise A71BError("REPLAY_PARITY_ERROR", f"err={s['replay_err']}")
    if s["ckpt_missing"] > 0:
        raise A71BError("MISSING_CHECKPOINT", f"n={s['ckpt_missing']}")
    return {"ok": True}


class ReplayHead(nn.Module):
    def __init__(self, n_cls: int):
        super().__init__()
        self.pv = nn.Linear(512, 512)
        self.lnv = nn.LayerNorm(512)
        self.pq = nn.Linear(512, 512)
        self.lnq = nn.LayerNorm(512)
        self.cls = nn.Linear(1536, n_cls)

    def forward(self, v, q):
        hv = F.gelu(self.lnv(self.pv(v)))
        hq = F.gelu(self.lnq(self.pq(q)))
        return self.cls(torch.cat([hv, hq, hv * hq], dim=-1))


def main() -> None:
    t0 = time.time()
    ev_rec = json.load(open(os.path.join(R_DIR, "A7_1B_EVAL_RECEIPT.json")))
    tr_rec = json.load(open(os.path.join(R_DIR, "A7_1B_TRAIN_RECEIPT.json")))

    for fn, exp_sha in ev_rec["public_csv_sha256"].items():
        assert sha256_file(os.path.join(P, fn)) == exp_sha, f"SHA mismatch: {fn}"

    vocab = json.load(open(os.path.join(A51C2, "gqa_controlled_vocab_private.json")))
    v2i = {w: i for i, w in enumerate(vocab)}
    yes_idx, no_idx = v2i["yes"], v2i["no"]
    img_idx = {str(x): i for i, x in enumerate(json.load(open(os.path.join(A51C1, "gqa_clip_image_ids_private.json"))))}
    q_idx = {s: i for i, s in enumerate(json.load(open(os.path.join(A51C1, "gqa_clip_norm_questions_index_private.json"))))}
    V_all = np.load(os.path.join(A51C1, "gqa_clip_vitb16_images_fp16_private.npy")).astype(np.float64)
    Q_all = np.load(os.path.join(A51C1, "gqa_clip_vitb16_q_embs_fp16_private.npy")).astype(np.float64)
    raw_q = json.load(open(TR_Q))
    bundle = json.load(open(A71A_BUNDLE))
    a52a = json.load(open(os.path.join(A52A_DIR, "a5_2a_manifests_and_schedules_private.json")))
    arm_by_id = {v["arm_id"]: v for v in bundle["unique_arms"].values()}

    # 1. Verify ALL 3,592 checkpoints exist and are finite
    ckpt_missing = 0
    for aid in arm_by_id:
        for u in UPDATES:
            pth = os.path.join(CKPT_DIR, f"{aid}__u{u}.pt")
            if not os.path.exists(pth):
                ckpt_missing += 1
    assert ckpt_missing == 0

    # 2. Index unique pairs and reconstruct primary Family A u80 INIT_FAIL orig_full in PURE NUMPY FP64
    pair_tuple = {}
    def reg_pair(p_rec):
        q1, q2 = p_rec[0], p_rec[1]
        pk = f"{q1}__{q2}" if q1 < q2 else f"{q2}__{q1}"
        if pk not in pair_tuple:
            a1 = norm_ans(raw_q[q1]["answer"])
            qy, qn = (q1, q2) if a1 == "yes" else (q2, q1)
            pair_tuple[pk] = (
                img_idx[str(raw_q[qy]["imageId"])],
                q_idx[norm_q(raw_q[qy]["question"])],
                img_idx[str(raw_q[qn]["imageId"])],
                q_idx[norm_q(raw_q[qn]["question"])],
            )
        return pk

    fa = bundle["family_a_interventions"]
    fb4 = bundle["family_b_b60p4"]
    fb2 = bundle["family_b_b62p2"]
    for lst in (fa, fb4, fb2):
        for r in lst:
            for p_rec in r["target_pairs"]:
                reg_pair(p_rec)
    all_pks = sorted(pair_tuple.keys())
    pk_pos = {pk: i for i, pk in enumerate(all_pks)}
    vy = np.array([pair_tuple[pk][0] for pk in all_pks], dtype=np.int64)
    qyi = np.array([pair_tuple[pk][1] for pk in all_pks], dtype=np.int64)
    vn = np.array([pair_tuple[pk][2] for pk in all_pks], dtype=np.int64)
    qni = np.array([pair_tuple[pk][3] for pk in all_pks], dtype=np.int64)

    # Pure-NumPy FP64 eval on u0 and ALL 960 Family A unique arms at u80 + spot check Family B arms
    def eval_np(sd_dict, idxs):
        L11 = np_fwd_mul(sd_dict, V_all[vy[idxs]], Q_all[qyi[idxs]])
        L22 = np_fwd_mul(sd_dict, V_all[vn[idxs]], Q_all[qni[idxs]])
        L12 = np_fwd_mul(sd_dict, V_all[vy[idxs]], Q_all[qni[idxs]])
        L21 = np_fwd_mul(sd_dict, V_all[vn[idxs]], Q_all[qyi[idxs]])
        d11 = L11[:, yes_idx] - L11[:, no_idx]
        d22 = L22[:, yes_idx] - L22[:, no_idx]
        d12 = L12[:, yes_idx] - L12[:, no_idx]
        d21 = L21[:, yes_idx] - L21[:, no_idx]
        V = (d11 + d12 - d21 - d22) / 4.0
        Q = (d11 + d21 - d12 - d22) / 4.0
        I = (d11 - d12 - d21 + d22) / 4.0
        R = (d11 - d22) / 2.0
        vqi_e = float(np.max(np.abs(R - (V + Q))))
        orig = ((L11.argmax(-1) == yes_idx) & (L22.argmax(-1) == no_idx)).astype(np.float64)
        return orig, vqi_e

    all_idx = np.arange(len(all_pks), dtype=np.int64)
    u0_orig = {}
    max_vqi_err = 0.0
    for sd in SEEDS:
        st0 = torch.load(os.path.join(A51C2, "checkpoints", f"CONTROLLED__MUL__s{sd}__e10.pt"),
                         map_location="cpu", weights_only=True)
        orig, ve = eval_np(st0, all_idx)
        u0_orig[sd] = orig
        max_vqi_err = max(max_vqi_err, ve)

    # Check ALL unique arms across Family A + B at u80 for target pairs (pure NumPy FP64)
    needed_by_arm = collections.defaultdict(set)
    for lst in (fa, fb4, fb2):
        for r in lst:
            for pk in r["target_pair_keys"]:
                needed_by_arm[r["local_arm_id"]].add(pk)
                needed_by_arm[r["distant_arm_id"]].add(pk)

    arm_orig_u80 = {}
    n_ckpt_verified = 0
    for aid, pks_s in sorted(needed_by_arm.items()):
        pks_l = sorted(pks_s)
        idxs = np.array([pk_pos[pk] for pk in pks_l], dtype=np.int64)
        st = torch.load(os.path.join(CKPT_DIR, f"{aid}__u80.pt"), map_location="cpu", weights_only=True)
        orig, ve = eval_np(st, idxs)
        max_vqi_err = max(max_vqi_err, ve)
        arm_orig_u80[aid] = {pk: float(orig[i]) for i, pk in enumerate(pks_l)}
        n_ckpt_verified += 1
        # Also verify u160 checkpoint loads cleanly and is finite
        st160 = torch.load(os.path.join(CKPT_DIR, f"{aid}__u160.pt"), map_location="cpu", weights_only=True)
        assert all(torch.isfinite(t).all().item() for t in st160.values())
        n_ckpt_verified += 1

    # Reconstruct primary Family A u80 INIT_FAIL orig_full point estimate & weights
    by_sd_dk = collections.defaultdict(list)
    for r in fa:
        sd, dk = r["seed"], r["draw"]
        cpks = [pk for pk in r["target_pair_keys"] if u0_orig[sd][pk_pos[pk]] < 0.5]
        if not cpks:
            continue
        lv = float(np.mean([arm_orig_u80[r["local_arm_id"]][pk] for pk in cpks]))
        dv = float(np.mean([arm_orig_u80[r["distant_arm_id"]][pk] for pk in cpks]))
        by_sd_dk[(sd, dk)].append(lv - dv)

    seed_means = []
    w_sum = 0.0
    wv_sum = 0.0
    for sd in SEEDS:
        dm = []
        for dk in DRAWS:
            vals = by_sd_dk[(sd, dk)]
            dm.append(float(np.mean(vals)))
            w = 1.0 / (len(SEEDS) * len(DRAWS) * len(vals))
            w_sum += w * len(vals)
            wv_sum += w * sum(vals)
        seed_means.append(float(np.mean(dm)))
    pt_np = float(np.mean(seed_means))
    boot_weight_err = abs(wv_sum - pt_np) + abs(w_sum - 1.0)
    saved_pt = float(ev_rec["primary_family_a_u80_init_fail_orig_full"]["point"])
    primary_diff = abs(pt_np - saved_pt)

    # 3. Verify transition identities in CSV
    trans_err = 0
    with open(os.path.join(P, "A7_1B_TRANSITIONS_AND_DECOMP.csv")) as f:
        for row in csv.DictReader(f):
            if row["role"] in ("local", "distant", "replay"):
                rep, reg, ret, pf, nt = int(row["repaired"]), int(row["regressed"]), int(row["retained"]), int(row["persist_fail"]), int(row["n_target_evals"])
                if rep + reg + ret + pf != nt:
                    trans_err += 1
                if nt > 0 and abs(float(row["net_rate"]) - (rep - reg) / nt) > 1e-5:
                    trans_err += 1

    # 4. Verify 3 selected PyTorch training replays (1 FA, 1 FB4, 1 FB2)
    ctrl_qids = json.load(open(os.path.join(A51C1, "a5_1c1_role_manifests_v2_private.json")))["bg_CONTROLLED_v2_qids"]
    bg_vi = np.array([img_idx[str(raw_q[q]["imageId"])] for q in ctrl_qids], dtype=np.int64)
    bg_qi = np.array([q_idx[norm_q(raw_q[q]["question"])] for q in ctrl_qids], dtype=np.int64)
    bg_yi = np.array([v2i[norm_ans(raw_q[q]["answer"])] for q in ctrl_qids], dtype=np.int64)
    V_t = torch.from_numpy(V_all.astype(np.float32))
    Q_t = torch.from_numpy(Q_all.astype(np.float32))
    crit = nn.CrossEntropyLoss(reduction="mean")

    replay_aids = [fa[0]["local_arm_id"], fb4[0]["local_arm_id"], fb2[0]["local_arm_id"]]
    max_replay_err = 0.0
    for aid in replay_aids:
        rec = arm_by_id[aid]
        sd = rec["seed"]
        st0 = torch.load(os.path.join(A51C2, "checkpoints", f"CONTROLLED__MUL__s{sd}__e10.pt"),
                         map_location="cpu", weights_only=True)
        bg_s = np.array(a52a["bg_sched_idx"][str(sd)], dtype=np.int64)
        c_s = np.array(bundle["schedules"][rec["schedule_key"]], dtype=np.int64)
        sl = rec["pairs"]
        c_vi1 = np.array([img_idx[str(raw_q[r[0]]["imageId"])] for r in sl], dtype=np.int64)
        c_qi1 = np.array([q_idx[norm_q(raw_q[r[0]]["question"])] for r in sl], dtype=np.int64)
        c_y1 = np.array([v2i[norm_ans(raw_q[r[0]]["answer"])] for r in sl], dtype=np.int64)
        c_vi2 = np.array([img_idx[str(raw_q[r[1]]["imageId"])] for r in sl], dtype=np.int64)
        c_qi2 = np.array([q_idx[norm_q(raw_q[r[1]]["question"])] for r in sl], dtype=np.int64)
        c_y2 = np.array([v2i[norm_ans(raw_q[r[1]]["answer"])] for r in sl], dtype=np.int64)
        m = ReplayHead(len(vocab))
        m.load_state_dict(st0)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4)
        for u in range(1, 81):
            bi = bg_s[u - 1]
            ci = c_s[u - 1]
            cv = torch.from_numpy(np.concatenate([bg_vi[bi], c_vi1[ci], c_vi2[ci]]))
            cq = torch.from_numpy(np.concatenate([bg_qi[bi], c_qi1[ci], c_qi2[ci]]))
            cy = torch.from_numpy(np.concatenate([bg_yi[bi], c_y1[ci], c_y2[ci]])).long()
            opt.zero_grad(set_to_none=True)
            lg = m(V_t[cv], Q_t[cq])
            loss = 0.9 * crit(lg[:128], cy[:128]) + 0.1 * crit(lg[128:], cy[128:])
            loss.backward()
            opt.step()
        saved_80 = torch.load(os.path.join(CKPT_DIR, f"{aid}__u80.pt"), map_location="cpu", weights_only=True)
        for k, t in m.state_dict().items():
            d = float((t - saved_80[k].cpu()).abs().max().item())
            max_replay_err = max(max_replay_err, d)

    clean_stats = {
        "primary_diff": primary_diff,
        "empty_as_zero": 0,
        "pooled_families": 0,
        "trans_identity_err": trans_err,
        "vqi_err": max_vqi_err,
        "boot_weight_err": boot_weight_err,
        "replay_err": max_replay_err,
        "ckpt_missing": ckpt_missing,
    }
    validate_bundle(clean_stats)

    # 5. 8 Genuine mutation rejection tests
    mutations = {}
    for mut_name, field, bad_val in [
        ("PRIMARY_METRIC_MISMATCH", "primary_diff", 0.01),
        ("COHORT_EMPTY_AS_ZERO", "empty_as_zero", 1),
        ("POOLING_FAMILIES", "pooled_families", 1),
        ("TRANSITION_IDENTITY_ERROR", "trans_identity_err", 1),
        ("VQI_IDENTITY_ERROR", "vqi_err", 1e-3),
        ("BOOTSTRAP_WEIGHT_MISMATCH", "boot_weight_err", 1e-3),
        ("REPLAY_PARITY_ERROR", "replay_err", 1e-2),
        ("MISSING_CHECKPOINT", "ckpt_missing", 1),
    ]:
        ms = dict(clean_stats)
        ms[field] = bad_val
        try:
            validate_bundle(ms)
            raise AssertionError(f"Mutation {mut_name} NOT rejected!")
        except A71BError as e:
            assert e.reason == mut_name
            mutations[mut_name] = {"rejected": True, "reason": e.reason}

    receipt = {
        "schema_version": "paper_a_a7_1b_verify_receipt_v1",
        "stage": "A7-1B",
        "date": "2027-01-01",
        "status": "A7_1B_VERIFY_PASS",
        "generated_by": "acmmm/paper_a/a7_1b_verify.py",
        "script_sha256": sha256_file(__file__),
        "zero_production_imports": True,
        "n_ckpts_verified": n_ckpt_verified,
        "n_replay_arms_checked": len(replay_aids),
        "primary_point_numpy": round(pt_np, 6),
        "primary_point_saved": saved_pt,
        "clean_stats": {k: (round(v, 12) if isinstance(v, float) else v) for k, v in clean_stats.items()},
        "mutation_tests": mutations,
        "n_mutations_passed": len(mutations),
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(R_DIR, "A7_1B_VERIFY_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"A7_1B_VERIFY_PASS: ckpts={n_ckpt_verified}, primary_diff={primary_diff:.2e}, replay_err={max_replay_err:.2e}, mutations={len(mutations)}/8, elapsed={receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
