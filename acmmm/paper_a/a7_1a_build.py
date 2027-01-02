"""A7-1A — Deterministic Matched Within-Target Corrective Transfer Benchmark Construction.

CPU-only, zero training, zero new inference, zero downloads, zero sealed access.
Uses ONLY existing verified GQA Tier-B d0/d1/d2 banks, metadata, and authorized
A5-1C2 frozen u0 predictions (CONTROLLED__MUL__s{seed}__e10.npz).
"""
from __future__ import annotations

import collections
import csv
import hashlib
import itertools
import json
import os
import re
import time

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R_DIR = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PROTO_PATH = os.path.join(P, "A7_1A_FROZEN_PROTOCOL.json")
TR_Q = os.path.join(DATA, "paper_a-a5_0b", "train_only", "train_balanced_questions.json")
A51B_DES = os.path.join(DATA, "paper_a-a5_1b", "a5_1b_designs_private.json")
A51C1 = os.path.join(DATA, "paper_a-a5_1c1")
A51C2 = os.path.join(DATA, "paper_a-a5_1c2")
A52A_DIR = os.path.join(DATA, "paper_a-a5_2a")
A52B_DIR = os.path.join(DATA, "paper_a-a5_2b")
OUT_PRIV = os.path.join(DATA, "paper_a-a7_1a")

SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = ["TB_R4_d0", "TB_R4_d1", "TB_R4_d2"]
PREDS = ["in|s", "of|s", "on|s", "wearing|o"]
UPDATES = 160
CORR_BATCH = 8
SAVE_UPDATES = [0, 10, 20, 40, 80, 160]
CAUTION_TOKENS = frozenset({
    "not", "no", "never", "none", "any", "both", "all",
    "some", "either", "neither", "only", "different", "same",
})
CKPT_BYTES_EST = 9_257_187  # measured A5-2B K4_N64 u160 checkpoint size
GPU_SEC_PER_RUN_EST = 153.0 / 225.0  # measured A5-2B rate (0.68 s/run on A6000)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_obj(obj: object) -> str:
    s = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(s).hexdigest()


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower().rstrip("?.!")).strip()


def norm_ans(a: str) -> str:
    return a.strip().lower()


def pair_key(q1: str, q2: str) -> str:
    a, b = (q1, q2) if q1 < q2 else (q2, q1)
    return f"{a}__{b}"


def extract_pair_meta(q1: str, q2: str, comp: str, pred: str, raw_q: dict) -> dict:
    a1, a2 = norm_ans(raw_q[q1]["answer"]), norm_ans(raw_q[q2]["answer"])
    assert {a1, a2} == {"yes", "no"}, f"Pair {q1},{q2} answers={a1},{a2}"
    qy, qn = (q1, q2) if a1 == "yes" else (q2, q1)
    iy, in_ = str(raw_q[qy]["imageId"]), str(raw_q[qn]["imageId"])
    assert iy != in_, f"Same image in pair {qy},{qn}"
    nqy, nqn = norm_q(raw_q[qy]["question"]), norm_q(raw_q[qn]["question"])
    assert nqy != nqn, f"Same normalized wording in Tier-B pair {qy},{qn}"

    w_y, w_n = nqy.split(), nqn.split()
    ops_y = [s["operation"] for s in raw_q[qy].get("semantic", [])]
    ops_n = [s["operation"] for s in raw_q[qn].get("semantic", [])]
    ops_eq = (ops_y == ops_n)
    lead_y, lead_n = w_y[0], w_n[0]
    lead_eq = (lead_y == lead_n)
    caut_toks = sorted((set(w_y) | set(w_n)) & CAUTION_TOKENS)
    if not ops_eq:
        swap_lbl = "UNCERTAIN_OP_DIFF"
    elif caut_toks:
        swap_lbl = "CAUTION_TOKEN_PRESENT"
    elif not lead_eq:
        swap_lbl = "VALID_DIFF_INTERROGATIVE"
    else:
        swap_lbl = "VALID_SAME_OPS_INTERROGATIVE"

    return {
        "pk": pair_key(q1, q2),
        "qy": qy,
        "qn": qn,
        "iy": iy,
        "in": in_,
        "comp": comp,
        "pred": pred,
        "yes_frac": 0.5,
        "q_word_len_mean": 0.5 * (len(w_y) + len(w_n)),
        "q_char_len_mean": 0.5 * (len(nqy) + len(nqn)),
        "prog_depth_mean": 0.5 * (len(ops_y) + len(ops_n)),
        "lead_words": [lead_y, lead_n],
        "caution_present": bool(caut_toks),
        "caution_tokens": caut_toks,
        "ops_eq": ops_eq,
        "lead_eq": lead_eq,
        "swap_eligibility": swap_lbl,
    }


def block_stats(items: list[dict]) -> dict:
    n = len(items)
    assert n > 0
    lead_c = collections.Counter()
    for it in items:
        lead_c[it["lead_words"][0]] += 1
        lead_c[it["lead_words"][1]] += 1
    tot_l = 2 * n
    lead_hist = {k: v / tot_l for k, v in lead_c.items()}
    return {
        "n": n,
        "yes_frac": sum(it["yes_frac"] for it in items) / n,
        "mean_q_word_len": sum(it["q_word_len_mean"] for it in items) / n,
        "mean_prog_depth": sum(it["prog_depth_mean"] for it in items) / n,
        "lead_hist": lead_hist,
        "caution_rate": sum(1.0 for it in items if it["caution_present"]) / n,
        "swap_valid_diff_rate": sum(1.0 for it in items if it["swap_eligibility"] == "VALID_DIFF_INTERROGATIVE") / n,
        "mean_q_char_len": sum(it["q_char_len_mean"] for it in items) / n,
        "sorted_pks": tuple(sorted(it["pk"] for it in items)),
    }


def match_cost_tuple(a_items: list[dict], b_items: list[dict]) -> tuple:
    sa = block_stats(a_items)
    sb = block_stats(b_items)
    keys = set(sa["lead_hist"]) | set(sb["lead_hist"])
    tv = 0.5 * sum(abs(sa["lead_hist"].get(k, 0.0) - sb["lead_hist"].get(k, 0.0)) for k in keys)
    return (
        round(abs(sa["yes_frac"] - sb["yes_frac"]), 12),
        round(abs(sa["mean_q_word_len"] - sb["mean_q_word_len"]), 12),
        round(abs(sa["mean_prog_depth"] - sb["mean_prog_depth"]), 12),
        round(tv, 12),
        round(abs(sa["caution_rate"] - sb["caution_rate"]), 12),
        round(abs(sa["swap_valid_diff_rate"] - sb["swap_valid_diff_rate"]), 12),
        round(abs(sa["mean_q_char_len"] - sb["mean_q_char_len"]), 12),
        sa["sorted_pks"],
        sb["sorted_pks"],
    )


def cost_dict_from_tuple(ct: tuple) -> dict:
    return {
        "yes_frac_diff": ct[0],
        "mean_q_word_len_diff": ct[1],
        "mean_prog_depth_diff": ct[2],
        "lead_interrogative_tv": ct[3],
        "caution_rate_diff": ct[4],
        "swap_valid_diff_rate_diff": ct[5],
        "mean_q_char_len_diff": ct[6],
    }


def sum_numeric_costs(costs: list[tuple]) -> tuple:
    return tuple(round(sum(c[i] for c in costs), 12) for i in range(7))


def all_perfect_matchings(nodes: list[str]) -> list[list[tuple[str, str]]]:
    if not nodes:
        return [[]]
    first = nodes[0]
    out = []
    for i in range(1, len(nodes)):
        partner = nodes[i]
        rest = nodes[1:i] + nodes[i + 1:]
        for sub in all_perfect_matchings(rest):
            out.append([(first, partner)] + sub)
    return out


def make_index_schedule(seed: int, draw_idx: int, slot_tag: int) -> list[list[int]]:
    n_pairs = 64
    n_batches_per_cyc = n_pairs // CORR_BATCH  # 8
    n_cycs = UPDATES // n_batches_per_cyc  # 20
    assert n_cycs * n_batches_per_cyc == UPDATES
    rng = np.random.default_rng(seed * 1000000 + draw_idx * 100000 + slot_tag * 17 + 71)
    batches = []
    for _ in range(n_cycs):
        perm = rng.permutation(n_pairs).tolist()
        for b in range(n_batches_per_cyc):
            batches.append(perm[b * CORR_BATCH:(b + 1) * CORR_BATCH])
    for u in SAVE_UPDATES:
        if u == 0:
            continue
        vc = collections.Counter(idx for b in batches[:u] for idx in b)
        vals = [vc[i] for i in range(n_pairs)]
        assert max(vals) - min(vals) <= 1
    return batches


def build_shared_core(
    perm_bank: dict[str, list[dict]],
    preds: list[str],
    comps_by_p: dict[str, list[str]],
    focal_pred: str,
    excl_u: str,
    excl_v: str,
    core_size: int,
) -> list[dict]:
    assert core_size in (60, 62)
    core: list[dict] = []
    for pr in sorted(preds):
        if pr != focal_pred:
            for c in sorted(comps_by_p[pr]):
                core.extend(perm_bank[c][:2])  # 8 * 2 = 16 per other pred
        else:
            rem = sorted(c for c in comps_by_p[pr] if c not in (excl_u, excl_v))
            assert len(rem) == 6
            for ci, c in enumerate(rem):
                k = 3 if (core_size == 62 and ci < 2) else 2
                core.extend(perm_bank[c][:k])
    assert len(core) == core_size
    return core


def build_reference_map(target_pks: set[str], dk: str, a52b_draw: dict) -> dict:
    ov = {}
    exact_n64 = []
    for an in sorted(a52b_draw["arms"].keys()):
        if not (an.startswith("K4_N64") or an.startswith("K8_N128") or an.startswith("K8_N256")):
            continue
        arm_pks = {pair_key(r[0], r[1]) for r in a52b_draw["arms"][an]}
        inter = len(target_pks & arm_pks)
        if inter > 0:
            ov[an] = inter
            if an.startswith("K4_N64") and inter == len(target_pks):
                exact_n64.append(an)
    if exact_n64:
        status = "EXACT_DIRECT_A5_2B_K4_N64_SUBSET"
    elif ov:
        status = "PARTIAL_OVERLAP_ONLY_MISSING_MATCHED_DIRECT_ARM"
    else:
        status = "MISSING_REQUIRES_A7_1B_DIRECT_ARM"
    return {
        "replay128_status": "AVAILABLE_EXACT_MATCHED_BG_AND_INIT",
        "replay128_ckpt_u80_pattern": "$ACMMM_DATA/paper_a-a5_2a/checkpoints/REPLAY128__s{seed}__u80.pt",
        "replay128_ckpt_u160_pattern": "$ACMMM_DATA/paper_a-a5_2a/checkpoints/REPLAY128__s{seed}__u160.pt",
        "direct_status": status,
        "direct_target_overlap_counts": ov,
        "direct_exact_k4_n64_arms": exact_n64,
    }


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_PRIV, exist_ok=True)
    os.makedirs(R_DIR, exist_ok=True)

    proto = json.load(open(PROTO_PATH))
    assert proto["seeds"] == SEEDS and proto["draws"] == DRAWS and proto["predicates"] == PREDS

    designs = json.load(open(A51B_DES))["designs"]
    man = json.load(open(os.path.join(A51C1, "a5_1c1_role_manifests_v2_private.json")))
    probes = json.load(open(os.path.join(A51C1, "a5_1c1_balanced_probes_private.json")))
    vocab = json.load(open(os.path.join(A51C2, "gqa_controlled_vocab_private.json")))
    v2i = {w: i for i, w in enumerate(vocab)}
    yes_idx, no_idx = v2i["yes"], v2i["no"]
    a52a = json.load(open(os.path.join(A52A_DIR, "a5_2a_manifests_and_schedules_private.json")))
    a52b = json.load(open(os.path.join(A52B_DIR, "a5_2b_manifests_and_schedules_private.json")))
    raw_q = json.load(open(TR_Q))

    ret_imgs = set(man["retention_image_ids"])
    ucwp_imgs = {str(r[1]) for r in probes["uc_bal"] + probes["wp_bal"]} | {
        str(r[3]) for r in probes["uc_bal"] + probes["wp_bal"]
    }
    probe_imgs_by_draw = {}
    for dk in DRAWS:
        ui_imgs = set()
        for _comp, plist in designs[dk]["ui_bank_per_comp"].items():
            for r in plist:
                ui_imgs.add(str(r[1]))
                ui_imgs.add(str(r[3]))
        probe_imgs_by_draw[dk] = ucwp_imgs | ui_imgs

    # Load authorized u0 predictions (ZERO new inference)
    u0_preds = {}
    for sd in SEEDS:
        npz_path = os.path.join(A51C2, "predictions", f"CONTROLLED__MUL__s{sd}__e10.npz")
        z = np.load(npz_path)
        u0_preds[sd] = {dk: (z[f"fit_{dk}_p1"], z[f"fit_{dk}_p2"]) for dk in DRAWS}

    # Build canonical per-draw banks, deterministic half splits, and u0 failure masks
    draw_banks = {}
    draw_u0_fail = {}  # (sd, dk, pk) -> bool (True if orig_full == 0)
    draw_comps_by_p = {}
    pair_meta_by_draw = {}

    for di, dk in enumerate(DRAWS):
        dd = designs[dk]
        assert sorted(dd["selected_ps"]) == sorted(PREDS)
        bank = dd["control_K8_N256"]
        comps_by_p = collections.defaultdict(list)
        perm_bank = {}
        pk_map = {}
        seen_imgs = set()

        # Verify exact ordering used by A5-1C2: for comp, plist in sorted(bank.items())
        ordered_pks = []
        ordered_y12 = []
        for comp, plist in sorted(bank.items()):
            assert len(plist) == 8
            pred = plist[0][5]
            comps_by_p[pred].append(comp)
            items = []
            for r in plist:
                assert r[4] == comp and r[5] == pred
                meta = extract_pair_meta(r[0], r[2], comp, pred, raw_q)
                assert meta["iy"] not in seen_imgs and meta["in"] not in seen_imgs
                assert meta["iy"] not in probe_imgs_by_draw[dk] and meta["in"] not in probe_imgs_by_draw[dk]
                assert meta["iy"] not in ret_imgs and meta["in"] not in ret_imgs
                seen_imgs.add(meta["iy"])
                seen_imgs.add(meta["in"])
                items.append(meta)
                pk_map[meta["pk"]] = meta
                ordered_pks.append(meta["pk"])
                # y1, y2 match r[0], r[2] order in A5-1C2
                a1 = norm_ans(raw_q[r[0]]["answer"])
                a2 = norm_ans(raw_q[r[2]]["answer"])
                ordered_y12.append((v2i[a1], v2i[a2]))
            pi = PREDS.index(pred)
            ci = sorted(k for k, v in bank.items() if v[0][5] == pred).index(comp)
            rng = np.random.default_rng(71000 + di * 1000 + pi * 100 + ci * 7)
            order = rng.permutation(8).tolist()
            perm_bank[comp] = [items[idx] for idx in order]

        assert len(pk_map) == 256 and len(ordered_pks) == 256
        for pr in PREDS:
            assert len(comps_by_p[pr]) == 8
            comps_by_p[pr] = sorted(comps_by_p[pr])

        for sd in SEEDS:
            p1, p2 = u0_preds[sd][dk]
            assert len(p1) == 256 and len(p2) == 256
            for idx, (pk, (y1, y2)) in enumerate(zip(ordered_pks, ordered_y12)):
                ok = (int(p1[idx]) == y1) and (int(p2[idx]) == y2)
                draw_u0_fail[(sd, dk, pk)] = (not ok)

        draw_banks[dk] = perm_bank
        draw_comps_by_p[dk] = dict(comps_by_p)
        pair_meta_by_draw[dk] = pk_map

    # ------------------------------------------------------------------
    # FAMILY A: Controlled Exposure (N64, B60+4, exact symmetric matching)
    # ------------------------------------------------------------------
    family_a_interventions = []
    family_a_matchings = {}
    unique_arms: dict[str, dict] = {}
    fam_a_raw_arm_instances = 0

    def register_unique_arm(
        seed: int, dk: str, ordered_items: list[dict], sched_batches: list[list[int]],
        role_tag: str, family_id: str,
    ) -> str:
        pks = [it["pk"] for it in ordered_items]
        sched_sha = sha256_obj(sched_batches)
        sig = sha256_obj({
            "seed": seed,
            "draw": dk,
            "pks": pks,
            "bg_seed": str(seed),
            "init_ckpt": f"CONTROLLED__MUL__s{seed}__e10.pt",
            "sched_sha": sched_sha,
        })
        if sig not in unique_arms:
            unique_arms[sig] = {
                "arm_id": sig[:16],
                "arm_sig": sig,
                "seed": seed,
                "draw": dk,
                "pairs": [[it["qy"], it["qn"], it["comp"], it["pred"]] for it in ordered_items],
                "pair_keys": pks,
                "bg_schedule_seed": str(seed),
                "init_ckpt": f"$ACMMM_DATA/paper_a-a5_1c2/checkpoints/CONTROLLED__MUL__s{seed}__e10.pt",
                "schedule_sha256": sched_sha,
                "schedule_key": f"sched_{sched_sha[:16]}",
                "first_family": family_id,
                "families": [family_id],
                "example_role_tags": [role_tag],
            }
        else:
            rec = unique_arms[sig]
            if family_id not in rec["families"]:
                rec["families"].append(family_id)
            if len(rec["example_role_tags"]) < 4:
                rec["example_role_tags"].append(role_tag)
        return unique_arms[sig]["arm_id"]

    schedule_store: dict[str, list[list[int]]] = {}

    for di, dk in enumerate(DRAWS):
        perm_bank = draw_banks[dk]
        comps_by_p = draw_comps_by_p[dk]
        a52b_draw = a52b["draws"][dk]
        family_a_matchings[dk] = {}

        for pi, pr in enumerate(PREDS):
            nodes = sorted(comps_by_p[pr])
            best_score = None
            best_sol = None
            for matching in all_perfect_matchings(nodes):
                pair_choices = []
                total_vecs = []
                for u, v in matching:
                    hu0, hu1 = perm_bank[u][:4], perm_bank[u][4:]
                    hv0, hv1 = perm_bank[v][:4], perm_bank[v][4:]
                    c_same = (match_cost_tuple(hu0, hv0), match_cost_tuple(hu1, hv1))
                    c_cross = (match_cost_tuple(hu0, hv1), match_cost_tuple(hu1, hv0))
                    s_same = sum_numeric_costs(list(c_same))
                    s_cross = sum_numeric_costs(list(c_cross))
                    if (s_same, c_same[0][7], c_same[0][8]) <= (s_cross, c_cross[0][7], c_cross[0][8]):
                        pair_choices.append((u, v, ((0, 0, c_same[0]), (1, 1, c_same[1]))))
                        total_vecs.extend(c_same)
                    else:
                        pair_choices.append((u, v, ((0, 1, c_cross[0]), (1, 0, c_cross[1]))))
                        total_vecs.extend(c_cross)
                score = (sum_numeric_costs(total_vecs), tuple(sorted((u, v) for u, v, _ in pair_choices)))
                if best_score is None or score < best_score:
                    best_score = score
                    best_sol = pair_choices

            family_a_matchings[dk][pr] = [
                {"u": u, "v": v, "half_pairs": [[ru, rv] for ru, rv, _ in hp]}
                for u, v, hp in best_sol
            ]

            for pair_idx, (u, v, half_pairs) in enumerate(best_sol):
                b60 = build_shared_core(perm_bank, PREDS, comps_by_p, pr, u, v, 60)
                for ru, rv, c_tup in half_pairs:
                    su = perm_bank[u][4 * ru:4 * (ru + 1)]
                    tu = perm_bank[u][4 * (1 - ru):4 * (2 - ru)]
                    sv = perm_bank[v][4 * rv:4 * (rv + 1)]
                    tv = perm_bank[v][4 * (1 - rv):4 * (2 - rv)]

                    arm_u_items = b60 + su
                    arm_v_items = b60 + sv
                    assert len(arm_u_items) == 64 and len(arm_v_items) == 64

                    # Create two symmetric interventions sharing identical pair of arms
                    for focal_c, alt_c, s_loc, s_dist, tgt, f_rot, a_rot, loc_items, dist_items in [
                        (u, v, su, sv, tu, ru, rv, arm_u_items, arm_v_items),
                        (v, u, sv, su, tv, rv, ru, arm_v_items, arm_u_items),
                    ]:
                        tgt_pks = {it["pk"] for it in tgt}
                        ref_map = build_reference_map(tgt_pks, dk, a52b_draw)
                        slot_tag = pi * 100 + pair_idx * 10 + ru
                        for sd in SEEDS:
                            sched = make_index_schedule(sd, di, slot_tag)
                            sched_key = f"sched_{sha256_obj(sched)[:16]}"
                            if sched_key not in schedule_store:
                                schedule_store[sched_key] = sched
                            loc_id = register_unique_arm(
                                sd, dk, loc_items, sched,
                                f"FA__{dk}__s{sd}__{focal_c}__r{f_rot}__LOCAL",
                                "FAMILY_A_CONTROLLED_N64_B60P4",
                            )
                            dist_id = register_unique_arm(
                                sd, dk, dist_items, sched,
                                f"FA__{dk}__s{sd}__{focal_c}__r{f_rot}__DISTANT",
                                "FAMILY_A_CONTROLLED_N64_B60P4",
                            )
                            fam_a_raw_arm_instances += 2
                            cohorts = {
                                "INIT_FAIL": sorted(it["pk"] for it in tgt if draw_u0_fail[(sd, dk, it["pk"])]),
                                "INIT_MAST": sorted(it["pk"] for it in tgt if not draw_u0_fail[(sd, dk, it["pk"])]),
                                "ALL": sorted(tgt_pks),
                            }
                            family_a_interventions.append({
                                "intervention_id": f"FA__{dk}__s{sd}__{focal_c}__r{f_rot}",
                                "family": "FAMILY_A_CONTROLLED_N64_B60P4",
                                "variant": "B60P4",
                                "substitution_size": 4,
                                "shared_core_size": 60,
                                "draw": dk,
                                "seed": sd,
                                "predicate": pr,
                                "focal_comp": focal_c,
                                "alt_comp": alt_c,
                                "focal_rotation": f_rot,
                                "alt_rotation": a_rot,
                                "local_arm_id": loc_id,
                                "distant_arm_id": dist_id,
                                "schedule_key": sched_key,
                                "target_pairs": [[it["qy"], it["qn"], it["comp"], it["pred"]] for it in tgt],
                                "target_pair_keys": sorted(tgt_pks),
                                "cohorts": cohorts,
                                "target_wording_meta": [
                                    {
                                        "pk": it["pk"],
                                        "swap_eligibility": it["swap_eligibility"],
                                        "caution_present": it["caution_present"],
                                        "caution_tokens": it["caution_tokens"],
                                        "ops_eq": it["ops_eq"],
                                        "lead_eq": it["lead_eq"],
                                    }
                                    for it in tgt
                                ],
                                "match_balance": cost_dict_from_tuple(c_tup),
                                "references": ref_map,
                            })

    # ------------------------------------------------------------------
    # FAMILY B: Failure-Conditioned (authorized frozen u0 failures ONLY)
    # ------------------------------------------------------------------
    family_b_b60p4 = []
    family_b_b62p2 = []
    family_b_infeasible = []
    fam_b_raw_arm_instances = 0

    for di, dk in enumerate(DRAWS):
        perm_bank = draw_banks[dk]
        comps_by_p = draw_comps_by_p[dk]
        a52b_draw = a52b["draws"][dk]
        for sd in SEEDS:
            for pi, pr in enumerate(PREDS):
                comps = sorted(comps_by_p[pr])
                fails_by_c = {
                    c: [it for it in perm_bank[c] if draw_u0_fail[(sd, dk, it["pk"])]]
                    for c in comps
                }
                for ci, focal_c in enumerate(comps):
                    f_list = fails_by_c[focal_c]
                    # Try B60+4 first
                    alts_4 = [a for a in comps if a != focal_c and len(fails_by_c[a]) >= 4]
                    if len(f_list) >= 4 and alts_4:
                        best_c = None
                        best_choice = None
                        loc_combos = list(itertools.combinations(f_list, 4))
                        for alt_c in alts_4:
                            dist_combos = list(itertools.combinations(fails_by_c[alt_c], 4))
                            for s_loc in loc_combos:
                                for s_dist in dist_combos:
                                    ct = match_cost_tuple(list(s_loc), list(s_dist))
                                    if best_c is None or ct < best_c:
                                        best_c = ct
                                        best_choice = (alt_c, list(s_loc), list(s_dist))
                        alt_c, s_loc, s_dist = best_choice
                        s_loc_pks = {it["pk"] for it in s_loc}
                        tgt = [it for it in perm_bank[focal_c] if it["pk"] not in s_loc_pks]
                        assert len(tgt) == 4
                        b60 = build_shared_core(perm_bank, PREDS, comps_by_p, pr, focal_c, alt_c, 60)
                        sched = make_index_schedule(sd, di, 500 + pi * 10 + ci)
                        sched_key = f"sched_{sha256_obj(sched)[:16]}"
                        if sched_key not in schedule_store:
                            schedule_store[sched_key] = sched
                        loc_id = register_unique_arm(
                            sd, dk, b60 + s_loc, sched,
                            f"FB4__{dk}__s{sd}__{focal_c}__LOCAL",
                            "FAMILY_B_N64_B60P4",
                        )
                        dist_id = register_unique_arm(
                            sd, dk, b60 + s_dist, sched,
                            f"FB4__{dk}__s{sd}__{focal_c}__DISTANT",
                            "FAMILY_B_N64_B60P4",
                        )
                        fam_b_raw_arm_instances += 2
                        tgt_pks = {it["pk"] for it in tgt}
                        cohorts = {
                            "INIT_FAIL": sorted(it["pk"] for it in tgt if draw_u0_fail[(sd, dk, it["pk"])]),
                            "INIT_MAST": sorted(it["pk"] for it in tgt if not draw_u0_fail[(sd, dk, it["pk"])]),
                            "ALL": sorted(tgt_pks),
                        }
                        family_b_b60p4.append({
                            "intervention_id": f"FB4__{dk}__s{sd}__{focal_c}",
                            "family": "FAMILY_B_N64_B60P4",
                            "variant": "B60P4",
                            "substitution_size": 4,
                            "shared_core_size": 60,
                            "draw": dk,
                            "seed": sd,
                            "predicate": pr,
                            "focal_comp": focal_c,
                            "alt_comp": alt_c,
                            "focal_n_failures_u0": len(f_list),
                            "alt_n_failures_u0": len(fails_by_c[alt_c]),
                            "local_arm_id": loc_id,
                            "distant_arm_id": dist_id,
                            "schedule_key": sched_key,
                            "target_pairs": [[it["qy"], it["qn"], it["comp"], it["pred"]] for it in tgt],
                            "target_pair_keys": sorted(tgt_pks),
                            "cohorts": cohorts,
                            "target_wording_meta": [
                                {
                                    "pk": it["pk"],
                                    "swap_eligibility": it["swap_eligibility"],
                                    "caution_present": it["caution_present"],
                                    "caution_tokens": it["caution_tokens"],
                                    "ops_eq": it["ops_eq"],
                                    "lead_eq": it["lead_eq"],
                                }
                                for it in tgt
                            ],
                            "match_balance": cost_dict_from_tuple(best_c),
                            "references": build_reference_map(tgt_pks, dk, a52b_draw),
                        })
                        continue

                    # B60+4 infeasible -> try predefined reduced counterpart B62+2 (NEVER pooled)
                    b60p4_reason = "FOCAL_LT_4_FAILURES" if len(f_list) < 4 else "NO_ALT_WITH_4_FAILURES"
                    alts_2 = [a for a in comps if a != focal_c and len(fails_by_c[a]) >= 2]
                    if len(f_list) >= 2 and alts_2:
                        best_c = None
                        best_choice = None
                        loc_combos = list(itertools.combinations(f_list, 2))
                        for alt_c in alts_2:
                            dist_combos = list(itertools.combinations(fails_by_c[alt_c], 2))
                            for s_loc in loc_combos:
                                for s_dist in dist_combos:
                                    ct = match_cost_tuple(list(s_loc), list(s_dist))
                                    if best_c is None or ct < best_c:
                                        best_c = ct
                                        best_choice = (alt_c, list(s_loc), list(s_dist))
                        alt_c, s_loc, s_dist = best_choice
                        s_loc_pks = {it["pk"] for it in s_loc}
                        tgt = [it for it in perm_bank[focal_c] if it["pk"] not in s_loc_pks]
                        assert len(tgt) == 6
                        b62 = build_shared_core(perm_bank, PREDS, comps_by_p, pr, focal_c, alt_c, 62)
                        sched = make_index_schedule(sd, di, 700 + pi * 10 + ci)
                        sched_key = f"sched_{sha256_obj(sched)[:16]}"
                        if sched_key not in schedule_store:
                            schedule_store[sched_key] = sched
                        loc_id = register_unique_arm(
                            sd, dk, b62 + s_loc, sched,
                            f"FB2__{dk}__s{sd}__{focal_c}__LOCAL",
                            "FAMILY_B_N64_B62P2",
                        )
                        dist_id = register_unique_arm(
                            sd, dk, b62 + s_dist, sched,
                            f"FB2__{dk}__s{sd}__{focal_c}__DISTANT",
                            "FAMILY_B_N64_B62P2",
                        )
                        fam_b_raw_arm_instances += 2
                        tgt_pks = {it["pk"] for it in tgt}
                        cohorts = {
                            "INIT_FAIL": sorted(it["pk"] for it in tgt if draw_u0_fail[(sd, dk, it["pk"])]),
                            "INIT_MAST": sorted(it["pk"] for it in tgt if not draw_u0_fail[(sd, dk, it["pk"])]),
                            "ALL": sorted(tgt_pks),
                        }
                        family_b_b62p2.append({
                            "intervention_id": f"FB2__{dk}__s{sd}__{focal_c}",
                            "family": "FAMILY_B_N64_B62P2",
                            "variant": "B62P2",
                            "b60p4_infeasible_reason": b60p4_reason,
                            "substitution_size": 2,
                            "shared_core_size": 62,
                            "draw": dk,
                            "seed": sd,
                            "predicate": pr,
                            "focal_comp": focal_c,
                            "alt_comp": alt_c,
                            "focal_n_failures_u0": len(f_list),
                            "alt_n_failures_u0": len(fails_by_c[alt_c]),
                            "local_arm_id": loc_id,
                            "distant_arm_id": dist_id,
                            "schedule_key": sched_key,
                            "target_pairs": [[it["qy"], it["qn"], it["comp"], it["pred"]] for it in tgt],
                            "target_pair_keys": sorted(tgt_pks),
                            "cohorts": cohorts,
                            "target_wording_meta": [
                                {
                                    "pk": it["pk"],
                                    "swap_eligibility": it["swap_eligibility"],
                                    "caution_present": it["caution_present"],
                                    "caution_tokens": it["caution_tokens"],
                                    "ops_eq": it["ops_eq"],
                                    "lead_eq": it["lead_eq"],
                                }
                                for it in tgt
                            ],
                            "match_balance": cost_dict_from_tuple(best_c),
                            "references": build_reference_map(tgt_pks, dk, a52b_draw),
                        })
                    else:
                        reason = "FOCAL_LT_2_FAILURES" if len(f_list) < 2 else "NO_ALT_WITH_2_FAILURES"
                        family_b_infeasible.append({
                            "draw": dk,
                            "seed": sd,
                            "predicate": pr,
                            "focal_comp": focal_c,
                            "focal_n_failures_u0": len(f_list),
                            "b60p4_infeasible_reason": b60p4_reason,
                            "b62p2_infeasible_reason": reason,
                        })

    # ------------------------------------------------------------------
    # Save private manifest bundle
    # ------------------------------------------------------------------
    # Resource estimate
    fa_unique_ids = {r["local_arm_id"] for r in family_a_interventions} | {r["distant_arm_id"] for r in family_a_interventions}
    fb4_unique_ids = {r["local_arm_id"] for r in family_b_b60p4} | {r["distant_arm_id"] for r in family_b_b60p4}
    fb2_unique_ids = {r["local_arm_id"] for r in family_b_b62p2} | {r["distant_arm_id"] for r in family_b_b62p2}
    all_unique_ids = set(unique_arms.keys())
    total_unique = len(all_unique_ids)

    resource_rows = [
        {
            "subset": "FAMILY_A_CONTROLLED_B60P4",
            "n_interventions": len(family_a_interventions),
            "raw_arm_instances": fam_a_raw_arm_instances,
            "unique_arms_dedup": len(fa_unique_ids),
            "est_ckpt_storage_gib": round(len(fa_unique_ids) * 2 * CKPT_BYTES_EST / (1024 ** 3), 4),
            "est_a6000_gpu_min": round(len(fa_unique_ids) * GPU_SEC_PER_RUN_EST / 60.0, 2),
        },
        {
            "subset": "FAMILY_B_FAILURE_B60P4",
            "n_interventions": len(family_b_b60p4),
            "raw_arm_instances": len(family_b_b60p4) * 2,
            "unique_arms_dedup": len(fb4_unique_ids),
            "est_ckpt_storage_gib": round(len(fb4_unique_ids) * 2 * CKPT_BYTES_EST / (1024 ** 3), 4),
            "est_a6000_gpu_min": round(len(fb4_unique_ids) * GPU_SEC_PER_RUN_EST / 60.0, 2),
        },
        {
            "subset": "FAMILY_B_FAILURE_B62P2",
            "n_interventions": len(family_b_b62p2),
            "raw_arm_instances": len(family_b_b62p2) * 2,
            "unique_arms_dedup": len(fb2_unique_ids),
            "est_ckpt_storage_gib": round(len(fb2_unique_ids) * 2 * CKPT_BYTES_EST / (1024 ** 3), 4),
            "est_a6000_gpu_min": round(len(fb2_unique_ids) * GPU_SEC_PER_RUN_EST / 60.0, 2),
        },
        {
            "subset": "TOTAL_DEDUPLICATED_A_PLUS_B",
            "n_interventions": len(family_a_interventions) + len(family_b_b60p4) + len(family_b_b62p2),
            "raw_arm_instances": fam_a_raw_arm_instances + fam_b_raw_arm_instances,
            "unique_arms_dedup": total_unique,
            "est_ckpt_storage_gib": round(total_unique * 2 * CKPT_BYTES_EST / (1024 ** 3), 4),
            "est_a6000_gpu_min": round(total_unique * GPU_SEC_PER_RUN_EST / 60.0, 2),
        },
    ]

    bundle = {
        "schema_version": "paper_a_a7_1a_manifest_bundle_v1",
        "protocol_sha256": sha256_file(PROTO_PATH),
        "seeds": SEEDS,
        "draws": DRAWS,
        "predicates": PREDS,
        "training_spec": proto["training_schedule_spec"],
        "family_a_matchings": family_a_matchings,
        "family_a_interventions": family_a_interventions,
        "family_b_b60p4": family_b_b60p4,
        "family_b_b62p2": family_b_b62p2,
        "family_b_infeasible": family_b_infeasible,
        "unique_arms": unique_arms,
        "schedules": schedule_store,
        "resource_estimate": resource_rows,
    }
    bundle_path = os.path.join(OUT_PRIV, "a7_1a_manifests_and_schedules_private.json")
    with open(bundle_path, "w") as f:
        json.dump(bundle, f)

    # ------------------------------------------------------------------
    # Write public-safe summary CSVs
    # ------------------------------------------------------------------
    # 1. Family A summary
    fa_rows = []
    for dk in DRAWS:
        for pr in PREDS:
            sub = [r for r in family_a_interventions if r["draw"] == dk and r["predicate"] == pr]
            all_tgt_pks = {pk for r in sub for pk in r["target_pair_keys"]}
            mean_if = float(np.mean([len(r["cohorts"]["INIT_FAIL"]) for r in sub]))
            mean_im = float(np.mean([len(r["cohorts"]["INIT_MAST"]) for r in sub]))
            mean_wl = float(np.mean([r["match_balance"]["mean_q_word_len_diff"] for r in sub]))
            max_wl = float(np.max([r["match_balance"]["mean_q_word_len_diff"] for r in sub]))
            mean_dp = float(np.mean([r["match_balance"]["mean_prog_depth_diff"] for r in sub]))
            mean_tv = float(np.mean([r["match_balance"]["lead_interrogative_tv"] for r in sub]))
            mean_ct = float(np.mean([r["match_balance"]["caution_rate_diff"] for r in sub]))
            ref_c = collections.Counter(r["references"]["direct_status"] for r in sub)
            fa_rows.append({
                "draw": dk,
                "predicate": pr,
                "n_interventions_5seeds": len(sub),
                "unique_target_pairs": len(all_tgt_pks),
                "mean_init_fail_per_tgt4": round(mean_if, 3),
                "mean_init_mast_per_tgt4": round(mean_im, 3),
                "mean_word_len_diff": round(mean_wl, 4),
                "max_word_len_diff": round(max_wl, 4),
                "mean_prog_depth_diff": round(mean_dp, 4),
                "mean_lead_tv": round(mean_tv, 4),
                "mean_caution_rate_diff": round(mean_ct, 4),
                "direct_missing_count": ref_c.get("MISSING_REQUIRES_A7_1B_DIRECT_ARM", 0),
                "direct_partial_count": ref_c.get("PARTIAL_OVERLAP_ONLY_MISSING_MATCHED_DIRECT_ARM", 0),
            })
    fa_csv = os.path.join(P, "A7_1A_FAMILY_A_SUMMARY.csv")
    with open(fa_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fa_rows[0].keys()))
        w.writeheader()
        w.writerows(fa_rows)

    # 2. Family B coverage
    fb_rows = []
    for sd in SEEDS:
        for dk in DRAWS:
            for pr in PREDS:
                n4 = sum(1 for r in family_b_b60p4 if r["seed"] == sd and r["draw"] == dk and r["predicate"] == pr)
                n2 = sum(1 for r in family_b_b62p2 if r["seed"] == sd and r["draw"] == dk and r["predicate"] == pr)
                inf_sub = [r for r in family_b_infeasible if r["seed"] == sd and r["draw"] == dk and r["predicate"] == pr]
                n_lt2 = sum(1 for r in inf_sub if r["b62p2_infeasible_reason"] == "FOCAL_LT_2_FAILURES")
                n_noa = sum(1 for r in inf_sub if r["b62p2_infeasible_reason"] == "NO_ALT_WITH_2_FAILURES")
                fb_rows.append({
                    "seed": sd,
                    "draw": dk,
                    "predicate": pr,
                    "total_focal_comps": 8,
                    "b60p4_feasible": n4,
                    "b62p2_feasible": n2,
                    "infeasible_total": len(inf_sub),
                    "infeasible_focal_lt2": n_lt2,
                    "infeasible_no_alt_ge2": n_noa,
                })
    fb_csv = os.path.join(P, "A7_1A_FAMILY_B_COVERAGE.csv")
    with open(fb_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fb_rows[0].keys()))
        w.writeheader()
        w.writerows(fb_rows)

    # 3. Nuisance balance summary
    nb_rows = []
    metrics = [
        "yes_frac_diff", "mean_q_word_len_diff", "mean_prog_depth_diff",
        "lead_interrogative_tv", "caution_rate_diff",
        "swap_valid_diff_rate_diff", "mean_q_char_len_diff",
    ]
    for label, lst in [
        ("FAMILY_A_B60P4", family_a_interventions),
        ("FAMILY_B_B60P4", family_b_b60p4),
        ("FAMILY_B_B62P2", family_b_b62p2),
    ]:
        if not lst:
            continue
        for m in metrics:
            vals = np.array([r["match_balance"][m] for r in lst], dtype=np.float64)
            nb_rows.append({
                "subset": label,
                "n_interventions": len(lst),
                "metric": m,
                "mean": round(float(np.mean(vals)), 6),
                "sd": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
                "median": round(float(np.median(vals)), 6),
                "p95": round(float(np.percentile(vals, 95)), 6),
                "max": round(float(np.max(vals)), 6),
            })
    nb_csv = os.path.join(P, "A7_1A_NUISANCE_BALANCE.csv")
    with open(nb_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(nb_rows[0].keys()))
        w.writeheader()
        w.writerows(nb_rows)

    # 4. Resource estimate CSV
    res_csv = os.path.join(P, "A7_1A_RESOURCE_ESTIMATE.csv")
    with open(res_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(resource_rows[0].keys()))
        w.writeheader()
        w.writerows(resource_rows)

    # 5. Proposed downstream scoring schema (NO new downstream outcomes)
    schema_path = os.path.join(P, "A7_1A_DOWNSTREAM_SCORING_SCHEMA.json")
    scoring_schema = {
        "schema_version": "paper_a_a7_1b_downstream_scoring_schema_v1",
        "status": "PROPOSED_ONLY_NO_OUTCOMES_COMPUTED",
        "pooling_rule": "Evaluate FAMILY_A_B60P4, FAMILY_B_B60P4, and FAMILY_B_B62P2 strictly separately. Never pool substitution sizes.",
        "cohorts": ["INIT_FAIL", "INIT_MAST", "ALL"],
        "updates": [80, 160],
        "wording_regimes": ["orig_full", "orig_yn", "swap_full", "swap_yn"],
        "wording_caution_stratification": [
            "ALL_TARGETS",
            "EXCLUDE_CAUTION_TOKEN_PRESENT",
            "VALID_DIFF_INTERROGATIVE_ONLY",
            "LEAVE_ONE_PREDICATE_OUT",
        ],
        "primary_estimand": {
            "name": "paired_local_minus_distant_transfer",
            "definition": "For each eligible intervention i=(seed, draw, focal_comp, rotation) and target pair t in T_i: delta_{i,t} = acc(local_i, t) - acc(distant_i, t).",
            "aggregation": "Mean delta across target pairs within intervention (weighted identically in point estimate and bootstrap), averaged across rotations/draws within seed, then mean/SD/range/sign (+/-/=) across SEEDS=[42,1027,3407,67,666].",
        },
        "secondary_estimands": {
            "replay_adjusted_utility": {
                "local_minus_replay": "acc(local_i, t) - acc(REPLAY128_seed, t)",
                "distant_minus_replay": "acc(distant_i, t) - acc(REPLAY128_seed, t)",
                "net_replay_adjusted": "(acc(local_i, t) - acc(REPLAY128_seed, t)) - (acc(distant_i, t) - acc(REPLAY128_seed, t))",
            },
            "transitions_vs_u0": {
                "repaired": "u0 == 0 and u_end == 1",
                "regressed": "u0 == 1 and u_end == 0",
                "retained": "u0 == 1 and u_end == 1",
                "persist_fail": "u0 == 0 and u_end == 0",
                "net_rate": "(repaired - regressed) / N_cohort",
            },
            "wording_did": "(local_orig - distant_orig) - (local_swap - distant_swap)",
            "counterfactual_2x2_decomposition": {
                "V": "(d11 + d12 - d21 - d22) / 4",
                "Q": "(d11 + d21 - d12 - d22) / 4",
                "I": "(d11 - d12 - d21 + d22) / 4",
                "R": "(d11 - d22) / 2",
                "identity_check": "max |R - (V + Q)| <= 1e-12",
            },
        },
        "uncertainty": {
            "method": "Composition-clustered bootstrap (B=2000, fixed RNG seed) resampling focal compositions with replacement.",
            "matched_weighting_rule": "Each cluster resample computes the exact same pair-count/intervention weighting as the point estimate.",
            "reported_fields": ["seed_mean", "seed_sd", "seed_min", "seed_max", "pos_neg_tie", "comp_cluster_ci95_lo", "comp_cluster_ci95_hi", "n_clusters", "n_obs"],
        },
    }
    with open(schema_path, "w") as f:
        json.dump(scoring_schema, f, indent=2, sort_keys=True)

    receipt = {
        "schema_version": "paper_a_a7_1a_build_receipt_v1",
        "stage": "A7-1A",
        "date": "2027-01-01",
        "status": "A7_1A_BUILD_COMPLETE",
        "generated_by": "acmmm/paper_a/a7_1a_build.py",
        "script_sha256": sha256_file(__file__),
        "protocol_sha256": sha256_file(PROTO_PATH),
        "private_bundle_path": "$ACMMM_DATA/paper_a-a7_1a/a7_1a_manifests_and_schedules_private.json",
        "private_bundle_sha256": sha256_file(bundle_path),
        "private_bundle_bytes": os.path.getsize(bundle_path),
        "public_csv_sha256": {
            "A7_1A_FAMILY_A_SUMMARY.csv": sha256_file(fa_csv),
            "A7_1A_FAMILY_B_COVERAGE.csv": sha256_file(fb_csv),
            "A7_1A_NUISANCE_BALANCE.csv": sha256_file(nb_csv),
            "A7_1A_RESOURCE_ESTIMATE.csv": sha256_file(res_csv),
            "A7_1A_DOWNSTREAM_SCORING_SCHEMA.json": sha256_file(schema_path),
        },
        "counts": {
            "family_a_interventions": len(family_a_interventions),
            "family_a_raw_arm_instances": fam_a_raw_arm_instances,
            "family_a_unique_arms": len(fa_unique_ids),
            "family_b_b60p4_interventions": len(family_b_b60p4),
            "family_b_b62p2_interventions": len(family_b_b62p2),
            "family_b_infeasible_records": len(family_b_infeasible),
            "total_unique_arms_dedup": total_unique,
            "total_unique_schedules": len(schedule_store),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(R_DIR, "A7_1A_BUILD_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"DONE A7-1A BUILD: FA={len(family_a_interventions)} (uniq={len(fa_unique_ids)}), "
          f"FB4={len(family_b_b60p4)}, FB2={len(family_b_b62p2)}, INF={len(family_b_infeasible)}, "
          f"TOTAL_UNIQ={total_unique}, elapsed={receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
