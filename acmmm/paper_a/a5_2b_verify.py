"""A5-2B Task 4 — Zero-production-import independent verifier for all 450 retained checkpoints."""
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
A51C1 = os.path.join(DATA, "paper_a-a5_1c1")
A51C2 = os.path.join(DATA, "paper_a-a5_1c2")
OUT_PRIV = os.path.join(DATA, "paper_a-a5_2b")
CKPT_DIR = os.path.join(OUT_PRIV, "checkpoints")
PRED_DIR = os.path.join(OUT_PRIV, "predictions")

SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = ["TB_R4_d0", "TB_R4_d1", "TB_R4_d2"]


class A52BError(Exception):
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


def validate_bundle(b: dict) -> dict:
    if b["pair_exposure_imbalance"] > 0:
        raise A52BError("PAIR_EXPOSURE_IMBALANCE", f"imb={b['pair_exposure_imbalance']}")
    if b["duplicated_rotation"] > 0:
        raise A52BError("DUPLICATED_ROTATION", f"dup={b['duplicated_rotation']}")
    if b["wrong_composition"] > 0:
        raise A52BError("WRONG_COMPOSITION", f"n={b['wrong_composition']}")
    if b["schedule_err"] > 0:
        raise A52BError("SCHEDULE_CORRUPTION", f"err={b['schedule_err']}")
    if b["probe_overlap"] > 0:
        raise A52BError("PROBE_LEAKAGE", f"ov={b['probe_overlap']}")
    if b["n_non_tie_pred_err"] > 0:
        raise A52BError("PREDICTION_CORRUPTION", f"n={b['n_non_tie_pred_err']}")
    if abs(b["replay_diff"]) > 1e-6:
        raise A52BError("REPLAY_CORRUPTION", f"diff={b['replay_diff']}")
    if abs(b["agg_diff"]) > 1e-6:
        raise A52BError("AGGREGATION_CORRUPTION", f"diff={b['agg_diff']}")
    return {"ok": True}


def main() -> None:
    t0 = time.time()
    bld = json.load(open(os.path.join(R_DIR, "A5_2B_BUILD_RECEIPT.json")))
    tr = json.load(open(os.path.join(R_DIR, "A5_2B_TRAIN_RECEIPT.json")))

    bpath = os.path.join(OUT_PRIV, "a5_2b_manifests_and_schedules_private.json")
    assert sha256_file(bpath) == bld["private_bundle_sha256"]
    bundle = json.load(open(bpath))
    cond_arms = bundle["cond_arms"]

    raw_q = json.load(open(TR_Q))
    probes = json.load(open(os.path.join(A51C1, "a5_1c1_balanced_probes_private.json")))
    probe_imgs = {r[1] for r in probes["uc_bal"] + probes["wp_bal"]} | {r[3] for r in probes["uc_bal"] + probes["wp_bal"]}

    # 1. Independently verify exact 256-pair partition & schedule balance across ALL conditions/draws/seeds
    for dk in DRAWS:
        dd = bundle["draws"][dk]
        arms = dd["arms"]
        pks = lambda lst: {(min(x[0], x[1]), max(x[0], x[1])) for x in lst}
        ref_u = pks(arms["K8_N256_all"])
        assert len(ref_u) == 256
        for cond, an_list in cond_arms.items():
            u_set = set()
            for an in an_list:
                s = pks(arms[an])
                assert not (u_set & s)
                u_set |= s
                for q1, q2, _, _ in arms[an]:
                    assert str(raw_q[q1]["imageId"]) not in probe_imgs
                    assert str(raw_q[q2]["imageId"]) not in probe_imgs
            assert u_set == ref_u
        for sd in SEEDS:
            for an, al in arms.items():
                sc = bundle["schedules"][f"{dk}__s{sd}__{an}"]
                assert len(sc) == 160
                n_p = len(al)
                for u in (10, 20, 40, 80, 160):
                    vc = collections.Counter(i for b in sc[:u] for i in b)
                    vals = [vc[i] for i in range(n_p)]
                    assert max(vals) - min(vals) <= 1

    # 2. Pure-NumPy FP64 verification of ALL 450 retained checkpoints on UC_bal & WP_bal
    img_idx = {str(x): i for i, x in enumerate(json.load(open(os.path.join(A51C1, "gqa_clip_image_ids_private.json"))))}
    q_idx = {s: i for i, s in enumerate(json.load(open(os.path.join(A51C1, "gqa_clip_norm_questions_index_private.json"))))}
    V_all = np.load(os.path.join(A51C1, "gqa_clip_vitb16_images_fp16_private.npy")).astype(np.float64)
    Q_all = np.load(os.path.join(A51C1, "gqa_clip_vitb16_q_embs_fp16_private.npy")).astype(np.float64)

    def orient_arrs(plist):
        vy, qyi, vn, qni = [], [], [], []
        for r in plist:
            q1, q2 = r[0], r[2]
            qy, qn = (q1, q2) if norm_ans(raw_q[q1]["answer"]) == "yes" else (q2, q1)
            vy.append(img_idx[str(raw_q[qy]["imageId"])]); qyi.append(q_idx[norm_q(raw_q[qy]["question"])])
            vn.append(img_idx[str(raw_q[qn]["imageId"])]); qni.append(q_idx[norm_q(raw_q[qn]["question"])])
        return np.array(vy), np.array(qyi), np.array(vn), np.array(qni)

    uc_a = orient_arrs(probes["uc_bal"])
    wp_a = orient_arrs(probes["wp_bal"])

    n_ckpts = 0; n_pred_tot = 0; tie_details = []
    all_arm_names = [an for lst in cond_arms.values() for an in lst]
    for sd in SEEDS:
        for dk in DRAWS:
            for an in all_arm_names:
                tag = f"{dk}__s{sd}__{an}"
                for u in (80, 160):
                    st = torch.load(os.path.join(CKPT_DIR, f"{tag}__u{u}.pt"), map_location="cpu", weights_only=True)
                    pr = np.load(os.path.join(PRED_DIR, f"{tag}__u{u}.npz"))
                    for sname, arrs in [("uc", uc_a), ("wp", wp_a)]:
                        for vi, qi, k in [(arrs[0], arrs[1], f"{sname}_p1"), (arrs[2], arrs[3], f"{sname}_p2")]:
                            lg = np_fwd_mul(st, V_all[vi], Q_all[qi])
                            p = lg.argmax(-1); ref = pr[k]; n_pred_tot += len(p)
                            for idx_d in np.where(p != ref)[0]:
                                gap = float(lg[idx_d, p[idx_d]] - lg[idx_d, ref[idx_d]])
                                tie_details.append({"ckpt": f"{tag}__u{u}", "set": k, "idx": int(idx_d), "gap": gap})
                    n_ckpts += 1

    non_tie = [t for t in tie_details if t["gap"] > 1e-4]
    assert n_ckpts == 450 and len(non_tie) == 0, f"ckpts={n_ckpts}, non_tie={len(non_tie)}"

    # 3. Verify CSV hashes & independently recompute C1 & C2 at u80 UC_bal
    p_eval = os.path.join(P, "A5_2B_EVAL_RESULTS.csv")
    assert sha256_file(p_eval) == tr["csv_shas"]["eval"]
    erows = list(csv.DictReader(open(p_eval)))
    def cval(cond, sd):
        return float(np.mean([np.mean([float(r["strict_pair_acc"]) for r in erows if r["cond"] == cond and int(r["seed"]) == sd and r["draw"] == dk and r["update"] == "80" and r["set"] == "UC_bal"]) for dk in DRAWS]))
    c1 = float(np.mean([cval("K8_N64", sd) - cval("K2_N64", sd) for sd in SEEDS]))
    c2 = float(np.mean([cval("K8_N256", sd) - cval("K8_N64", sd) for sd in SEEDS]))
    d1 = abs(c1 - float(tr["C1_K8N64_minus_K2N64_u80_UC"]["mean"]))
    d2 = abs(c2 - float(tr["C2_K8N256_minus_K8N64_u80_UC"]["mean"]))
    assert max(d1, d2) <= 1e-5

    # 4. 8 genuine mutation tests through validate_bundle
    base_b = {
        "pair_exposure_imbalance": 0, "duplicated_rotation": 0, "wrong_composition": 0,
        "schedule_err": 0, "probe_overlap": 0, "n_non_tie_pred_err": 0,
        "replay_diff": 0.0, "agg_diff": max(d1, d2),
    }
    assert validate_bundle(base_b)["ok"] is True
    def mut(fn):
        c = dict(base_b); fn(c); return c
    muts = [
        ("PAIR_EXPOSURE_IMBALANCE", lambda c: c.__setitem__("pair_exposure_imbalance", 1)),
        ("DUPLICATED_ROTATION", lambda c: c.__setitem__("duplicated_rotation", 1)),
        ("WRONG_COMPOSITION", lambda c: c.__setitem__("wrong_composition", 1)),
        ("SCHEDULE_CORRUPTION", lambda c: c.__setitem__("schedule_err", 1)),
        ("PROBE_LEAKAGE", lambda c: c.__setitem__("probe_overlap", 1)),
        ("PREDICTION_CORRUPTION", lambda c: c.__setitem__("n_non_tie_pred_err", 1)),
        ("REPLAY_CORRUPTION", lambda c: c.__setitem__("replay_diff", 1e-2)),
        ("AGGREGATION_CORRUPTION", lambda c: c.__setitem__("agg_diff", 1e-2)),
    ]
    mut_res = {}
    for exp_r, fn in muts:
        try:
            validate_bundle(mut(fn))
            raise AssertionError(f"Mutation {exp_r} NOT rejected!")
        except A52BError as e:
            assert e.reason == exp_r
            mut_res[exp_r] = {"expected": exp_r, "actual": e.reason, "exact_match": True}

    receipt = {
        "schema_version": "paper_a_a5_2b_verify_receipt_v1",
        "stage": "A5-2B",
        "date": "2027-01-01",
        "status": "A5_2B_VERIFY_PASS",
        "generated_by": "acmmm/paper_a/a5_2b_verify.py",
        "script_sha256": sha256_file(__file__),
        "zero_production_imports": True,
        "n_retained_ckpts_verified": n_ckpts,
        "n_pred_total": n_pred_tot,
        "n_raw_ties": len(tie_details),
        "n_non_tie_mismatches": len(non_tie),
        "tie_details": tie_details,
        "c1_diff_vs_receipt": d1,
        "c2_diff_vs_receipt": d2,
        "n_mutations_exact": len(mut_res),
        "n_mutations_total": len(muts),
        "mutations": mut_res,
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(R_DIR, "A5_2B_VERIFY_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"DONE A5-2B VERIFY: ckpts={n_ckpts}, preds={n_pred_tot}, ties={len(tie_details)}, non_tie={len(non_tie)}, mut={len(mut_res)}/{len(muts)}, elapsed={receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
