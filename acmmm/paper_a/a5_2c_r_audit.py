"""A5-2C-R — Within-Target Transfer Validity Audit (EXPLORATORY, CPU-only).

Reuses verified A5-1C2 u0, A5-2A REPLAY128 {u80,u160}, and A5-2B K4_N64 {u80,u160} checkpoints.
Zero training, downloads, new splits, hyperparameter sweeps, or sealed access.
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
A51C1 = os.path.join(DATA, "paper_a-a5_1c1")
A51C2 = os.path.join(DATA, "paper_a-a5_1c2")
A52A = os.path.join(DATA, "paper_a-a5_2a")
A52B = os.path.join(DATA, "paper_a-a5_2b")
OUT_PRIV = os.path.join(DATA, "paper_a-a5_2c_r")

SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = ["TB_R4_d0", "TB_R4_d1", "TB_R4_d2"]
UPDATES = [80, 160]
CAUTION_TOKENS = {"not", "no", "never", "none", "any", "both", "all", "some", "either", "neither", "only", "different", "same"}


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


def eval_2x2(st: dict, V_all: np.ndarray, Q_all: np.ndarray,
             vy: np.ndarray, qyi: np.ndarray, vn: np.ndarray, qni: np.ndarray,
             yes_idx: int, no_idx: int) -> dict:
    L11 = np_fwd_mul(st, V_all[vy], Q_all[qyi])
    L22 = np_fwd_mul(st, V_all[vn], Q_all[qni])
    L12 = np_fwd_mul(st, V_all[vy], Q_all[qni])
    L21 = np_fwd_mul(st, V_all[vn], Q_all[qyi])
    d11 = L11[:, yes_idx] - L11[:, no_idx]
    d22 = L22[:, yes_idx] - L22[:, no_idx]
    d12 = L12[:, yes_idx] - L12[:, no_idx]
    d21 = L21[:, yes_idx] - L21[:, no_idx]
    orig_full = ((L11.argmax(-1) == yes_idx) & (L22.argmax(-1) == no_idx)).astype(np.float64)
    swap_full = ((L12.argmax(-1) == yes_idx) & (L21.argmax(-1) == no_idx)).astype(np.float64)
    orig_yn = ((d11 >= 0.0) & (d22 < 0.0)).astype(np.float64)
    swap_yn = ((d12 >= 0.0) & (d21 < 0.0)).astype(np.float64)
    orig_comp = orig_yn * (1.0 - orig_full)
    swap_comp = swap_yn * (1.0 - swap_full)
    V = (d11 + d12 - d21 - d22) / 4.0
    Q = (d11 + d21 - d12 - d22) / 4.0
    I = (d11 - d12 - d21 + d22) / 4.0
    R = (d11 - d22) / 2.0
    # Explicit identity check
    assert float(np.max(np.abs(R - (V + Q)))) <= 1e-12
    return {
        "orig_full": orig_full, "swap_full": swap_full,
        "orig_yn": orig_yn, "swap_yn": swap_yn,
        "orig_comp": orig_comp, "swap_comp": swap_comp,
        "V": V, "Q": Q, "I": I, "R": R,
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

    # Explicit np.bool_ regression guard
    assert (float(np.bool_(True)) + float(np.bool_(True))) * 0.5 == 1.0
    assert (float(np.bool_(True)) + float(np.bool_(False))) * 0.5 == 0.5
    assert (float(np.bool_(False)) + float(np.bool_(False))) * 0.5 == 0.0

    vocab = json.load(open(os.path.join(A51C2, "gqa_controlled_vocab_private.json")))
    v2i = {w: i for i, w in enumerate(vocab)}
    yes_idx, no_idx = v2i["yes"], v2i["no"]
    img_idx = {str(x): i for i, x in enumerate(json.load(open(os.path.join(A51C1, "gqa_clip_image_ids_private.json"))))}
    q_idx = {s: i for i, s in enumerate(json.load(open(os.path.join(A51C1, "gqa_clip_norm_questions_index_private.json"))))}
    V_all = np.load(os.path.join(A51C1, "gqa_clip_vitb16_images_fp16_private.npy")).astype(np.float64)
    Q_all = np.load(os.path.join(A51C1, "gqa_clip_vitb16_q_embs_fp16_private.npy")).astype(np.float64)

    raw_q = json.load(open(TR_Q))
    b2b = json.load(open(os.path.join(A52B, "a5_2b_manifests_and_schedules_private.json")))
    k4_list = b2b["cond_arms"]["K4_N64"]
    a52c_r = json.load(open(os.path.join(R_DIR, "A5_2C_AUDIT_RECEIPT.json")))

    # Step 2: Swapped-wording semantic validity metadata audit
    swap_val_counts = collections.Counter()
    swap_val_by_pred = collections.defaultdict(collections.Counter)
    draw_meta = {}
    for dk in DRAWS:
        dd = b2b["draws"][dk]
        all256 = dd["arms"]["K8_N256_all"]
        vy, qyi, vn, qni, comps, preds, pks, groups = [], [], [], [], [], [], [], []
        pk_to_arm = {(min(r[0], r[1]), max(r[0], r[1])): an for an in k4_list for r in dd["arms"][an]}
        ac = {an: set(dd["arm_comps"][an]) for an in k4_list}
        role_map = {}

        for r in all256:
            q1, q2, comp, pred = r[0], r[1], r[2], r[3]
            a1, a2 = norm_ans(raw_q[q1]["answer"]), norm_ans(raw_q[q2]["answer"])
            assert {a1, a2} == {"yes", "no"}
            qy, qn = (q1, q2) if a1 == "yes" else (q2, q1)
            nqy, nqn = norm_q(raw_q[qy]["question"]), norm_q(raw_q[qn]["question"])
            assert nqy != nqn, "Tier B pair must have different wording"

            # Check lexical caution tokens (negation/quantifiers)
            t1, t2 = set(nqy.split()), set(nqn.split())
            caut = bool((t1 | t2) & CAUTION_TOKENS)
            # Check asymmetry in semantic program ops (excluding select/object IDs)
            ops1 = [s["operation"] for s in raw_q[qy].get("semantic", [])]
            ops2 = [s["operation"] for s in raw_q[qn].get("semantic", [])]
            ops_eq = (ops1 == ops2)
            # Check if both questions share identical leading interrogative word (e.g. "is", "are", "does", "do")
            lead_eq = (nqy.split()[0] == nqn.split()[0])
            if not ops_eq:
                lbl = "UNCERTAIN_OP_DIFF"
            elif caut:
                lbl = "CAUTION_TOKEN_PRESENT"
            elif not lead_eq:
                lbl = "VALID_DIFF_INTERROGATIVE"
            else:
                lbl = "VALID_SAME_OPS_INTERROGATIVE"
            swap_val_counts[lbl] += 1
            swap_val_by_pred[pred][lbl] += 1

            vy.append(img_idx[str(raw_q[qy]["imageId"])])
            qyi.append(q_idx[nqy])
            vn.append(img_idx[str(raw_q[qn]["imageId"])])
            qni.append(q_idx[nqn])
            comps.append(comp); preds.append(pred)
            pk = (min(q1, q2), max(q1, q2)); pks.append(pk)
            d_an = pk_to_arm[pk]
            scu = [an for an in k4_list if an != d_an and comp in ac[an]]
            abs_a = [an for an in k4_list if comp not in ac[an]]
            assert len(scu) == 1 and len(abs_a) == 2
            role_map[pk] = {"direct": d_an, "local": scu[0], "distant": abs_a,
                            "group": "G01" if "g01" in d_an else "G23"}
            groups.append(role_map[pk]["group"])

        draw_meta[dk] = {
            "vy": np.array(vy, dtype=np.int64), "qyi": np.array(qyi, dtype=np.int64),
            "vn": np.array(vn, dtype=np.int64), "qni": np.array(qni, dtype=np.int64),
            "comps": comps, "preds": preds, "pks": pks, "groups": groups, "role_map": role_map,
        }

    # Steps 3–6: Full paired evaluation across all seeds, draws, updates
    summary_rows = []
    trans_rows = []
    pred_rows = []
    # Store pair-level (local - distant) vectors for composition-clustered bootstrap at u80/u160
    boot_data = {(u, m): [] for u in UPDATES for m in ("orig_full", "swap_full", "orig_yn", "swap_yn")}
    # Track per-(seed, draw, u) scalars for LOPO and exact reproduction
    rec_k4_u80_fail = []
    rec_k4_u160_fail = []
    rec_k4_u80_mast = []
    seed_did_u80 = collections.defaultdict(list)
    seed_did_u160 = collections.defaultdict(list)

    METRICS = ["orig_full", "swap_full", "orig_yn", "swap_yn", "orig_comp", "swap_comp", "V", "Q", "I"]

    for sd in SEEDS:
        st0 = torch.load(os.path.join(A51C2, "checkpoints", f"CONTROLLED__MUL__s{sd}__e10.pt"),
                         map_location="cpu", weights_only=True)
        for dk in DRAWS:
            dm = draw_meta[dk]
            ev0 = eval_2x2(st0, V_all, Q_all, dm["vy"], dm["qyi"], dm["vn"], dm["qni"], yes_idx, no_idx)
            m0 = ev0["orig_full"] > 0.5
            ms0 = ev0["swap_full"] > 0.5
            cohorts = {
                "ALL_256": np.ones(256, dtype=bool),
                "INIT_FAIL": ~m0,
                "INIT_MAST": m0,
                "JOINT_FAIL": (~m0) & (~ms0),
                "JOINT_MAST": m0 & ms0,
            }
            for u in UPDATES:
                st_rp = torch.load(os.path.join(A52A, "checkpoints", f"REPLAY128__s{sd}__u{u}.pt"),
                                   map_location="cpu", weights_only=True)
                ev_rp = eval_2x2(st_rp, V_all, Q_all, dm["vy"], dm["qyi"], dm["vn"], dm["qni"], yes_idx, no_idx)
                ev_arms = {an: eval_2x2(
                    torch.load(os.path.join(A52B, "checkpoints", f"{dk}__s{sd}__{an}__u{u}.pt"),
                               map_location="cpu", weights_only=True),
                    V_all, Q_all, dm["vy"], dm["qyi"], dm["vn"], dm["qni"], yes_idx, no_idx)
                    for an in k4_list}

                # Assemble paired per-pair vectors (already float64!)
                rm = dm["role_map"]
                roles = {role: {m: np.empty(256, dtype=np.float64) for m in METRICS}
                         for role in ("direct", "local", "distant", "replay")}
                for i, pk in enumerate(dm["pks"]):
                    info = rm[pk]
                    for m in METRICS:
                        roles["direct"][m][i] = ev_arms[info["direct"]][m][i]
                        roles["local"][m][i] = ev_arms[info["local"]][m][i]
                        roles["distant"][m][i] = 0.5 * (ev_arms[info["distant"][0]][m][i] + ev_arms[info["distant"][1]][m][i])
                        roles["replay"][m][i] = ev_rp[m][i]

                # Track exact A5-2C reproduction
                if u == 80:
                    rec_k4_u80_fail.append((sd, float(np.mean(roles["local"]["orig_full"][~m0] - roles["distant"]["orig_full"][~m0]))))
                    rec_k4_u80_mast.append((sd, float(np.mean(roles["local"]["orig_full"][m0] - roles["distant"]["orig_full"][m0]))))
                else:
                    rec_k4_u160_fail.append((sd, float(np.mean(roles["local"]["orig_full"][~m0] - roles["distant"]["orig_full"][~m0]))))

                # Wording DiD on INIT_FAIL: (local_orig - distant_orig) - (local_swap - distant_swap)
                did_v = (roles["local"]["orig_full"] - roles["distant"]["orig_full"]) - (roles["local"]["swap_full"] - roles["distant"]["swap_full"])
                if u == 80:
                    seed_did_u80[sd].append(float(np.mean(did_v[~m0])))
                else:
                    seed_did_u160[sd].append(float(np.mean(did_v[~m0])))

                # Save bootstrap observations (INIT_FAIL)
                for m in ("orig_full", "swap_full", "orig_yn", "swap_yn"):
                    for i in np.where(~m0)[0]:
                        boot_data[(u, m)].append((sd, dk, dm["comps"][i], dm["preds"][i],
                                                  float(roles["local"][m][i] - roles["distant"][m][i])))

                # Cohort summaries
                for cname, cmask in cohorts.items():
                    nc = int(np.sum(cmask))
                    if nc == 0:
                        continue
                    for m in METRICS:
                        dv, lv, av, rv = (roles[r][m][cmask] for r in ("direct", "local", "distant", "replay"))
                        summary_rows.append({
                            "seed": sd, "draw": dk, "update": u, "cohort": cname, "n_pairs": nc, "metric": m,
                            "direct": round(float(np.mean(dv)), 6),
                            "local": round(float(np.mean(lv)), 6),
                            "distant": round(float(np.mean(av)), 6),
                            "replay": round(float(np.mean(rv)), 6),
                            "direct_minus_local": round(float(np.mean(dv - lv)), 6),
                            "local_minus_distant": round(float(np.mean(lv - av)), 6),
                            "local_minus_replay": round(float(np.mean(lv - rv)), 6),
                            "distant_minus_replay": round(float(np.mean(av - rv)), 6),
                        })

                # Transition accounting vs u0 on ALL_256 (prevalence-weighted!) and INIT_FAIL / INIT_MAST
                for role in ("direct", "local", "distant", "replay"):
                    for m_key, b0_arr in [("orig_full", ev0["orig_full"]), ("swap_full", ev0["swap_full"])]:
                        p_vec = roles[role][m_key]
                        # Expected counts (exact for distant where pair value can be 0.0, 0.5, 1.0)
                        rep = float(np.sum((1.0 - b0_arr) * p_vec))
                        reg = float(np.sum(b0_arr * (1.0 - p_vec)))
                        ret = float(np.sum(b0_arr * p_vec))
                        pf = float(np.sum((1.0 - b0_arr) * (1.0 - p_vec)))
                        assert abs((rep + reg + ret + pf) - 256.0) <= 1e-9
                        trans_rows.append({
                            "seed": sd, "draw": dk, "update": u, "role": role, "metric": m_key,
                            "n_pairs": 256,
                            "n_init_fail": float(np.sum(1.0 - b0_arr)),
                            "n_init_mast": float(np.sum(b0_arr)),
                            "repaired": round(rep, 4), "regressed": round(reg, 4),
                            "retained": round(ret, 4), "persist_fail": round(pf, 4),
                            "net_pairs": round(rep - reg, 4),
                            "net_rate_all256": round((rep - reg) / 256.0, 6),
                        })

                # Per-predicate heterogeneity (INIT_FAIL)
                for pr in sorted(set(dm["preds"])):
                    pm = (~m0) & np.array([p == pr for p in dm["preds"]], dtype=bool)
                    if int(np.sum(pm)) == 0:
                        continue
                    pred_rows.append({
                        "seed": sd, "draw": dk, "update": u, "pred": pr, "n_fail": int(np.sum(pm)),
                        "local_minus_distant_orig": round(float(np.mean(roles["local"]["orig_full"][pm] - roles["distant"]["orig_full"][pm])), 6),
                        "local_minus_distant_swap": round(float(np.mean(roles["local"]["swap_full"][pm] - roles["distant"]["swap_full"][pm])), 6),
                        "local_minus_distant_orig_yn": round(float(np.mean(roles["local"]["orig_yn"][pm] - roles["distant"]["orig_yn"][pm])), 6),
                        "local_minus_distant_swap_yn": round(float(np.mean(roles["local"]["swap_yn"][pm] - roles["distant"]["swap_yn"][pm])), 6),
                    })
        print(f"DONE s{sd}", flush=True)

    # Exact A5-2C reproduction check
    def seed_mean_from_pairs(lst):
        return float(np.mean([np.mean([v for s, v in lst if s == sd]) for sd in SEEDS]))
    repro_u80_fail = seed_mean_from_pairs(rec_k4_u80_fail)
    repro_u160_fail = seed_mean_from_pairs(rec_k4_u160_fail)
    repro_u80_mast = seed_mean_from_pairs(rec_k4_u80_mast)
    assert abs(repro_u80_fail - a52c_r["k4_within_target_summaries"]["u80_INIT_FAIL_ALL_scu_minus_absent"]["mean"]) <= 1e-5
    assert abs(repro_u160_fail - a52c_r["k4_within_target_summaries"]["u160_INIT_FAIL_ALL_scu_minus_absent"]["mean"]) <= 1e-5
    assert abs(repro_u80_mast - a52c_r["k4_within_target_summaries"]["u80_INIT_MAST_ALL_scu_minus_absent"]["mean"]) <= 1e-5

    # Write CSVs
    def wcsv(path, rows):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    p_sum = os.path.join(P, "A5_2C_R_COHORT_CONTRASTS.csv")
    p_tr = os.path.join(P, "A5_2C_R_TRANSITIONS.csv")
    p_pr = os.path.join(P, "A5_2C_R_PREDICATE_HET.csv")
    wcsv(p_sum, summary_rows); wcsv(p_tr, trans_rows); wcsv(p_pr, pred_rows)

    # Helper for 5-seed summaries from summary_rows
    def s5(u, cohort, metric, col):
        return summarize_5seeds([
            float(np.mean([r[col] for r in summary_rows
                           if r["seed"] == sd and r["update"] == u and r["cohort"] == cohort and r["metric"] == metric]))
            for sd in SEEDS
        ])

    # Leave-one-predicate-out (LOPO) at u80 INIT_FAIL
    all_preds = sorted({r["pred"] for r in pred_rows})
    lopo = {}
    for drop_p in all_preds:
        for col in ("local_minus_distant_orig", "local_minus_distant_swap"):
            sd_v = [float(np.mean([r[col] for r in pred_rows if r["seed"] == sd and r["update"] == 80 and r["pred"] != drop_p]))
                    for sd in SEEDS]
            lopo[f"drop_{drop_p}__{col}"] = summarize_5seeds(sd_v)["mean"]

    # Composition-clustered bootstrap (2,000 resamples over unique compositions, preserving paired rows)
    rng = np.random.default_rng(20270520)
    boot_ci = {}
    for (u, m), obs in boot_data.items():
        by_c = collections.defaultdict(list)
        for (_, _, comp, _, val) in obs:
            by_c[comp].append(val)
        c_keys = sorted(by_c.keys())
        c_sums = np.array([sum(by_c[k]) for k in c_keys], dtype=np.float64)
        c_cnts = np.array([len(by_c[k]) for k in c_keys], dtype=np.float64)
        nc = len(c_keys)
        bmeans = np.empty(2000, dtype=np.float64)
        for b in range(2000):
            idx = rng.integers(0, nc, size=nc)
            bmeans[b] = c_sums[idx].sum() / c_cnts[idx].sum()
        boot_ci[f"u{u}__{m}"] = {
            "point": round(float(c_sums.sum() / c_cnts.sum()), 6),
            "ci95_lo": round(float(np.percentile(bmeans, 2.5)), 6),
            "ci95_hi": round(float(np.percentile(bmeans, 97.5)), 6),
            "n_clusters": nc,
            "n_obs": int(c_cnts.sum()),
        }

    receipt = {
        "schema_version": "paper_a_a5_2c_r_audit_receipt_v1",
        "stage": "A5-2C-R",
        "date": "2027-01-01",
        "status": "A5_2C_R_AUDIT_COMPLETE",
        "exploratory": True,
        "generated_by": "acmmm/paper_a/a5_2c_r_audit.py",
        "script_sha256": sha256_file(__file__),
        "reproduction_parity_vs_a5_2c": {
            "u80_INIT_FAIL_diff": float(abs(repro_u80_fail - a52c_r["k4_within_target_summaries"]["u80_INIT_FAIL_ALL_scu_minus_absent"]["mean"])),
            "u160_INIT_FAIL_diff": float(abs(repro_u160_fail - a52c_r["k4_within_target_summaries"]["u160_INIT_FAIL_ALL_scu_minus_absent"]["mean"])),
            "u80_INIT_MAST_diff": float(abs(repro_u80_mast - a52c_r["k4_within_target_summaries"]["u80_INIT_MAST_ALL_scu_minus_absent"]["mean"])),
        },
        "swap_semantic_validity_768_draw_pairs": dict(sorted(swap_val_counts.items())),
        "swap_semantic_validity_by_pred": {k: dict(sorted(v.items())) for k, v in sorted(swap_val_by_pred.items())},
        "local_minus_distant_key": {
            "u80_INIT_FAIL_orig_full": s5(80, "INIT_FAIL", "orig_full", "local_minus_distant"),
            "u80_INIT_FAIL_swap_full": s5(80, "INIT_FAIL", "swap_full", "local_minus_distant"),
            "u80_INIT_FAIL_orig_yn": s5(80, "INIT_FAIL", "orig_yn", "local_minus_distant"),
            "u80_INIT_FAIL_swap_yn": s5(80, "INIT_FAIL", "swap_yn", "local_minus_distant"),
            "u80_JOINT_FAIL_orig_full": s5(80, "JOINT_FAIL", "orig_full", "local_minus_distant"),
            "u80_JOINT_FAIL_swap_full": s5(80, "JOINT_FAIL", "swap_full", "local_minus_distant"),
            "u80_ALL_256_orig_full": s5(80, "ALL_256", "orig_full", "local_minus_distant"),
            "u80_ALL_256_swap_full": s5(80, "ALL_256", "swap_full", "local_minus_distant"),
            "u160_INIT_FAIL_orig_full": s5(160, "INIT_FAIL", "orig_full", "local_minus_distant"),
            "u160_INIT_FAIL_swap_full": s5(160, "INIT_FAIL", "swap_full", "local_minus_distant"),
            "u160_ALL_256_orig_full": s5(160, "ALL_256", "orig_full", "local_minus_distant"),
            "u160_ALL_256_swap_full": s5(160, "ALL_256", "swap_full", "local_minus_distant"),
        },
        "vqi_local_minus_distant_u80_INIT_FAIL": {
            "V": s5(80, "INIT_FAIL", "V", "local_minus_distant"),
            "Q": s5(80, "INIT_FAIL", "Q", "local_minus_distant"),
            "I": s5(80, "INIT_FAIL", "I", "local_minus_distant"),
        },
        "wording_DiD_INIT_FAIL": {
            "u80": summarize_5seeds([float(np.mean(seed_did_u80[sd])) for sd in SEEDS]),
            "u160": summarize_5seeds([float(np.mean(seed_did_u160[sd])) for sd in SEEDS]),
        },
        "lopo_u80_INIT_FAIL": lopo,
        "composition_clustered_bootstrap_95ci": boot_ci,
        "csv_shas": {"summary": sha256_file(p_sum), "trans": sha256_file(p_tr), "pred": sha256_file(p_pr)},
        "np_bool_regression_passed": True,
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(R_DIR, "A5_2C_R_AUDIT_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"DONE A5-2C-R AUDIT: u80 orig={receipt['local_minus_distant_key']['u80_INIT_FAIL_orig_full']['mean']:+.5f}, "
          f"swap={receipt['local_minus_distant_key']['u80_INIT_FAIL_swap_full']['mean']:+.5f}, "
          f"elapsed={receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
