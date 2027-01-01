"""A4-1E Task 1 — Candidate-only nesting feasibility & schedule freeze.

ZERO A4 production imports. CPU-only. ZERO probe or development outcome access.
Reconstructs exact A4-1C Y-RANDOM eligibility pool, preserves existing k128 subsets,
and deterministically extends k128 ⊂ k256 ⊂ k512 ⊂ k1024 without replacement while
maintaining full image disjointness (2*k unique images per subset).

If any seed/draw cannot reach 1,024 image-disjoint pairs, exits with FEASIBILITY_FAILED
and writes no training schedule.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import os
import re
import time
import zipfile

import numpy as np
from scipy.special import erf
import torch

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
A40_RAW = os.path.join(DATA, "paper_a-a4_0", "raw_meta")
A41A_MAN = os.path.join(DATA, "paper_a-a4_1a", "a4_1a_manifests_seed42_private.json")
A41B = os.path.join(DATA, "paper_a-a4_1b")
CKPT_1B = os.path.join(A41B, "checkpoints")
A41C = os.path.join(DATA, "paper_a-a4_1c")
OUT_PRIV = os.path.join(DATA, "paper_a-a4_1e")

SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = [0, 1, 2]
KS = [128, 256, 512, 1024]
TIE_TOL = 1e-6
UPDATES = 160
BATCH_PAIRS = 32
EXP_A41C_SUB_SHA = "8c1b3d2a03c69cee881577a6f6fa43a6efec89496d6a36949cc90188d04ce5d8"

OFF_CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've", "couldnt": "couldn't",
    "couldn'tve": "couldn't've", "couldnt've": "couldn't've", "didnt": "didn't", "doesnt": "doesn't",
    "dont": "don't", "hadnt": "hadn't", "hadnt've": "hadn't've", "hadn'tve": "hadn't've",
    "hasnt": "hasn't", "havent": "haven't", "hed": "he'd", "hed've": "he'd've", "he'dve": "he'd've",
    "hes": "he's", "howd": "how'd", "howll": "how'll", "hows": "how's", "Id've": "I'd've",
    "I'dve": "I'd've", "Im": "I'm", "Ive": "I've", "isnt": "isn't", "itd": "it'd",
    "itd've": "it'd've", "it'dve": "it'd've", "itll": "it'll", "let's": "let's", "maam": "ma'am",
    "mightnt": "mightn't", "mightnt've": "mightn't've", "mightn'tve": "mightn't've",
    "mightve": "might've", "mustnt": "mustn't", "mustve": "must've", "neednt": "needn't",
    "notve": "not've", "oclock": "o'clock", "oughtnt": "oughtn't", "ow's'at": "'ow's'at",
    "'ows'at": "'ow's'at", "'ow'sat": "'ow's'at", "shant": "shan't", "shed've": "she'd've",
    "she'dve": "she'd've", "she's": "she's", "shouldve": "should've", "shouldnt": "shouldn't",
    "shouldnt've": "shouldn't've", "shouldn'tve": "shouldn't've", "somebody'd": "somebodyd",
    "somebodyd've": "somebodyd've", "somebody'dve": "somebody'd've", "somebodyll": "somebody'll",
    "somebodys": "somebody's", "someoned": "someone'd", "someoned've": "someone'd've",
    "someone'dve": "someone'd've", "someonell": "someone'll", "someones": "someone's",
    "somethingd": "something'd", "somethingd've": "something'd've", "something'dve": "something'd've",
    "somethingll": "something'll", "thats": "that's", "thered": "there'd", "thered've": "there'd've",
    "there'dve": "there'd've", "therere": "there're", "theres": "there's", "theyd": "they'd",
    "theyd've": "they'd've", "they'dve": "they'd've", "theyll": "they'll", "theyre": "they're",
    "theyve": "they've", "twas": "'twas", "wasnt": "wasn't", "wed've": "we'd've",
    "we'dve": "we'd've", "weve": "we've", "werent": "weren't", "whatll": "what'll",
    "whatre": "what're", "whats": "what's", "whatve": "what've", "whens": "when's",
    "whered": "where'd", "wheres": "where's", "whereve": "where've", "whod": "who'd",
    "whod've": "who'd've", "who'dve": "who'd've", "wholl": "who'll", "whos": "who's",
    "whove": "who've", "whyll": "why'll", "whyre": "why're", "whys": "why's", "wont": "won't",
    "wouldve": "would've", "wouldnt": "wouldn't", "wouldnt've": "wouldn't've",
    "wouldn'tve": "wouldn't've", "yall": "y'all", "yall'll": "y'all'll", "y'allll": "y'all'll",
    "yall'd've": "y'all'd've", "y'alld've": "y'all'd've", "y'alldve": "y'all'd've",
    "youd": "you'd", "youd've": "you'd've", "you'dve": "you'd've", "youll": "you'll",
    "youre": "you're", "youve": "you've",
}
MANUAL_MAP = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
ARTICLES = {"a", "an", "the"}
PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
COMMA_STRIP = re.compile(r"(\d)(\,)(\d)")
PUNCT = [";", r"/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-", ">", "<", "@", "`", ",", "?", "!"]


def off_norm_ans(ans: str) -> str:
    s = ans.replace("\n", " ").replace("\t", " ").strip()
    has_cn = COMMA_STRIP.search(s) is not None
    o = s
    for p in PUNCT:
        o = o.replace(p, "" if ((p + " " in s or " " + p in s) or has_cn) else " ")
    o = PERIOD_STRIP.sub("", o)
    out = [MANUAL_MAP.get(w, w) for w in o.lower().split() if MANUAL_MAP.get(w, w) not in ARTICLES]
    return " ".join(OFF_CONTRACTIONS.get(w, w) for w in out)


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower().rstrip("?.!")).strip()


def soft_target_val(c: int) -> float:
    return min(1.0, c * 0.3) if c < 4 else 1.0


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def ln_np(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + 1e-5)) * w + b


def mul_fwd_np(v: np.ndarray, q: np.ndarray, w: dict) -> np.ndarray:
    hv = gelu_np(ln_np(v @ w["pv.weight"].T + w["pv.bias"], w["lnv.weight"], w["lnv.bias"]))
    hq = gelu_np(ln_np(q @ w["pq.weight"].T + w["pq.bias"], w["lnq.weight"], w["lnq.bias"]))
    z = np.concatenate([hv, hq, hv * hq], axis=-1)
    return z @ w["cls.weight"].T + w["cls.bias"]


def bce_sum_np(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return (np.maximum(logits, 0.0) - logits * targets + np.log1p(np.exp(-np.abs(logits)))).sum(axis=-1)


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_PRIV, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    sub1c_path = os.path.join(A41C, "a4_1c_subsets_and_schedules_private.json")
    sub1c_sha = sha256_file(sub1c_path)
    assert sub1c_sha == EXP_A41C_SUB_SHA, f"A4-1C SHA mismatch: {sub1c_sha}"
    sub1c = json.load(open(sub1c_path))

    ir = {int(k): v for k, v in json.load(open(A41A_MAN))["B40"].items()}
    vocab = json.load(open(os.path.join(A41B, "b40_s42_bg_vocab3000_private.json")))
    v2i = {w: i for i, w in enumerate(vocab)}
    v_npz = np.load(os.path.join(A41B, "clip_vitb16_images_fp16_private.npz"), allow_pickle=False)
    img_idx = {int(iid): i for i, iid in enumerate(v_npz["image_ids"])}
    V_all = v_npz["embeddings"].astype(np.float32)
    q_idx = {s: i for i, s in enumerate(json.load(open(os.path.join(A41B, "clip_norm_questions_index_private.json"))))}
    Q_all = np.load(os.path.join(A41B, "clip_vitb16_q_embs_fp16_private.npy")).astype(np.float32)

    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Questions_Train_mscoco.zip")) as zf:
        qs = json.loads(zf.read("v2_OpenEnded_mscoco_train2014_questions.json"))["questions"]
    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Annotations_Train_mscoco.zip")) as zf:
        anns = json.loads(zf.read("v2_mscoco_train2014_annotations.json"))["annotations"]
    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Complementary_Pairs_Train_mscoco.zip")) as zf:
        pairs = json.loads(zf.read("v2_mscoco_train2014_complementary_pairs.json"))

    q_by_id = {int(q["question_id"]): q for q in qs}
    a_by_id = {int(a["question_id"]): a for a in anns}
    bg_qids = [int(q) for q in sub1c["bg_qids"]]
    bg_q_set = {norm_q(q_by_id[q]["question"]) for q in bg_qids}

    # Candidate-only normalization & eligibility (ZERO probe/dev outcome access!)
    nc, ans_cnts, modal, mcnt, uniq = {}, {}, {}, {}, {}
    for qid, q in q_by_id.items():
        if ir[int(q["image_id"])] != "candidate":
            continue
        c = collections.Counter()
        for x in a_by_id[qid]["answers"]:
            ra = x["answer"]
            if ra not in nc:
                nc[ra] = off_norm_ans(ra)
            c[nc[ra]] += 1
        ans_cnts[qid] = c
        t2 = c.most_common(2)
        modal[qid], mcnt[qid] = t2[0][0], t2[0][1]
        uniq[qid] = (len(t2) == 1 or t2[0][1] > t2[1][1])

    seen_e, cand_pairs = set(), []
    for q1, q2 in pairs:
        q1, q2 = int(q1), int(q2)
        ek = (min(q1, q2), max(q1, q2))
        if ek in seen_e:
            continue
        seen_e.add(ek)
        if ir[int(q_by_id[q1]["image_id"])] != "candidate" or ir[int(q_by_id[q2]["image_id"])] != "candidate":
            continue
        if uniq[q1] and uniq[q2] and mcnt[q1] >= 7 and mcnt[q2] >= 7 and modal[q1] != modal[q2]:
            cand_pairs.append(ek)
    cand_pairs.sort()

    vi1 = np.array([img_idx[int(q_by_id[p[0]]["image_id"])] for p in cand_pairs], dtype=np.int64)
    qi1 = np.array([q_idx[norm_q(q_by_id[p[0]]["question"])] for p in cand_pairs], dtype=np.int64)
    vi2 = np.array([img_idx[int(q_by_id[p[1]]["image_id"])] for p in cand_pairs], dtype=np.int64)
    qi2 = np.array([q_idx[norm_q(q_by_id[p[1]]["question"])] for p in cand_pairs], dtype=np.int64)
    pair_imgs = {p: (int(q_by_id[p[0]]["image_id"]), int(q_by_id[p[1]]["image_id"])) for p in cand_pairs}
    y1_w = [modal[p[0]] for p in cand_pairs]
    y2_w = [modal[p[1]] for p in cand_pairs]
    is_yn_pair = np.array([
        (a_by_id[p[0]]["answer_type"] == "yes/no" and a_by_id[p[1]]["answer_type"] == "yes/no" and {y1_w[i], y2_w[i]} == {"yes", "no"})
        for i, p in enumerate(cand_pairs)
    ], dtype=bool)
    yn_pos = np.where(is_yn_pair)[0]
    yt1_yn = np.zeros((len(yn_pos), len(vocab)), dtype=np.float32)
    yt2_yn = np.zeros((len(yn_pos), len(vocab)), dtype=np.float32)
    for k, i in enumerate(yn_pos):
        for ans, cnt in ans_cnts[cand_pairs[i][0]].items():
            ci = v2i.get(ans)
            if ci is not None:
                yt1_yn[k, ci] = soft_target_val(cnt)
        for ans, cnt in ans_cnts[cand_pairs[i][1]].items():
            ci = v2i.get(ans)
            if ci is not None:
                yt2_yn[k, ci] = soft_target_val(cnt)

    feas_rows = []
    subsets_out = {}
    pair_orders_out = {}
    all_feasible = True

    for sd in SEEDS:
        ck = torch.load(os.path.join(CKPT_1B, f"MUL__s{sd}__ep10.pt"), map_location="cpu")
        w = {k: v.numpy().astype(np.float32, copy=False) for k, v in ck["state_dict"].items()}

        n_yn = len(yn_pos)
        pred1 = np.empty(n_yn, dtype=np.int64)
        pred2 = np.empty(n_yn, dtype=np.int64)
        d1 = np.empty(n_yn, dtype=np.float64)
        d2 = np.empty(n_yn, dtype=np.float64)
        bce_m = np.empty(n_yn, dtype=np.float64)
        for i0 in range(0, n_yn, 1024):
            i1 = min(n_yn, i0 + 1024)
            pi = yn_pos[i0:i1]
            s1 = mul_fwd_np(V_all[vi1[pi]], Q_all[qi1[pi]], w)
            s2 = mul_fwd_np(V_all[vi2[pi]], Q_all[qi2[pi]], w)
            pred1[i0:i1] = np.argmax(s1, axis=-1)
            pred2[i0:i1] = np.argmax(s2, axis=-1)
            b1 = bce_sum_np(s1, yt1_yn[i0:i1])
            b2 = bce_sum_np(s2, yt2_yn[i0:i1])
            bce_m[i0:i1] = 0.5 * (b1 + b2)
            for j in range(i1 - i0):
                p_idx = int(pi[j])
                c1, c2 = v2i[y1_w[p_idx]], v2i[y2_w[p_idx]]
                d1[i0 + j] = float(s1[j, c1] - s1[j, c2])
                d2[i0 + j] = float(s2[j, c1] - s2[j, c2])

        R_arr = 0.5 * (d1 - d2)
        B_arr = 0.5 * (d1 + d2)

        elig_pairs = []
        meta = {}
        for k, p_idx in enumerate(yn_pos):
            p = cand_pairs[int(p_idx)]
            pw1, pw2 = vocab[int(pred1[k])], vocab[int(pred2[k])]
            c1_ok = (pw1 == y1_w[int(p_idx)])
            c2_ok = (pw2 == y2_w[int(p_idx)])
            if not ((pw1 == pw2) and (c1_ok != c2_ok)):
                continue
            if (d1[k] > TIE_TOL) and (-d2[k] > TIE_TOL):
                cat = "COMPETITOR"
            elif R_arr[k] > TIE_TOL:
                cat = "OVERRIDE"
            elif R_arr[k] < -TIE_TOL:
                cat = "REVERSE"
            else:
                cat = "NEUTRAL"
            elig_pairs.append(p)
            meta[p] = {
                "cat": cat,
                "pred_word": pw1,
                "qtype": a_by_id[p[0]]["question_type"],
                "norm_q": norm_q(q_by_id[p[0]]["question"]),
                "rep_in_bg": norm_q(q_by_id[p[0]]["question"]) in bg_q_set,
                "bce": float(bce_m[k]),
                "R": float(R_arr[k]),
                "absB": float(abs(B_arr[k])),
                "y1_word": y1_w[int(p_idx)],
            }
        elig_set = set(elig_pairs)
        elig_uniq_imgs = len({im for p in elig_pairs for im in pair_imgs[p]})

        subsets_sd = {}
        orders_sd = {}
        for dr in DRAWS:
            k128 = [tuple(int(x) for x in p) for p in sub1c["subsets"][str(sd)][f"d{dr}"]["Y-RANDOM"]]
            assert len(k128) == 128
            assert all(p in elig_set for p in k128), f"k128 pair not in reconstructed eligible pool s{sd} d{dr}!"
            used_imgs = set()
            for p in k128:
                i1, i2 = pair_imgs[p]
                assert i1 not in used_imgs and i2 not in used_imgs
                used_imgs.add(i1); used_imgs.add(i2)
            assert len(used_imgs) == 256

            # Remaining candidate pairs sorted canonically, then deterministic shuffled extension
            used_pairs = set(k128)
            rem = [p for p in elig_pairs if p not in used_pairs]
            rng = np.random.default_rng(seed=sd * 100000 + dr * 1000 + 1415)
            ext_order = rng.permutation(len(rem))
            full_list = list(k128)
            for idx in ext_order:
                p = rem[int(idx)]
                i1, i2 = pair_imgs[p]
                if i1 in used_imgs or i2 in used_imgs:
                    continue
                used_imgs.add(i1); used_imgs.add(i2)
                full_list.append(p)
                if len(full_list) == 1024:
                    break
            ok_1024 = (len(full_list) == 1024)
            all_feasible = all_feasible and ok_1024
            if not ok_1024:
                print(f"INFEASIBLE [s{sd} d{dr}]: reached {len(full_list)}/1024 (elig={len(elig_pairs)}, uniq_imgs={elig_uniq_imgs})", flush=True)
                continue

            subsets_sd[f"d{dr}"] = {}
            orders_sd[f"d{dr}"] = {}
            for ksz in KS:
                sub_k = full_list[:ksz]
                assert len({im for p in sub_k for im in pair_imgs[p]}) == 2 * ksz
                subsets_sd[f"d{dr}"][f"k{ksz}"] = [list(p) for p in sub_k]
                if ksz == 128:
                    ord_k = list(sub1c["pair_orders"][str(sd)][f"d{dr}"])
                else:
                    rng_o = np.random.default_rng(seed=sd * 1000000 + dr * 10000 + ksz * 10 + 7)
                    n_cycles = (UPDATES * BATCH_PAIRS + ksz - 1) // ksz
                    seq = []
                    for _ in range(n_cycles):
                        seq.extend(rng_o.permutation(ksz).tolist())
                    ord_k = seq[:UPDATES * BATCH_PAIRS]
                # Verify no duplicates within any batch & balanced exposure (max-min <= 1) at every saved ckpt
                for u in range(UPDATES):
                    bt = ord_k[u * BATCH_PAIRS:(u + 1) * BATCH_PAIRS]
                    assert len(set(bt)) == BATCH_PAIRS
                for u in [0, 10, 20, 40, 80, 160]:
                    cnts = np.bincount(np.array(ord_k[:u * BATCH_PAIRS], dtype=np.int64), minlength=ksz)
                    assert int(cnts.max() - cnts.min()) <= 1, f"Exposure imbalance s{sd} d{dr} k{ksz} u{u}: {cnts.min()}..{cnts.max()}"
                orders_sd[f"d{dr}"][f"k{ksz}"] = ord_k

                # Composition summary row
                cats_c = collections.Counter(meta[p]["cat"] for p in sub_k)
                pred_c = collections.Counter(meta[p]["pred_word"] for p in sub_k)
                y1_c = collections.Counter(meta[p]["y1_word"] for p in sub_k)
                qtype_c = collections.Counter(meta[p]["qtype"] for p in sub_k)
                feas_rows.append({
                    "seed": sd, "draw": dr, "k": ksz,
                    "elig_pool": len(elig_pairs), "elig_uniq_imgs": elig_uniq_imgs,
                    "max_reached": len(full_list), "feasible": ok_1024,
                    "n_uniq_imgs": len({im for p in sub_k for im in pair_imgs[p]}),
                    "n_uniq_q": len({meta[p]["norm_q"] for p in sub_k}),
                    "frac_rep_bg": round(float(np.mean([meta[p]["rep_in_bg"] for p in sub_k])), 4),
                    "n_OVERRIDE": cats_c["OVERRIDE"], "n_REVERSE": cats_c["REVERSE"],
                    "n_COMPETITOR": cats_c["COMPETITOR"], "n_NEUTRAL": cats_c["NEUTRAL"],
                    "n_pred_yes": pred_c["yes"], "n_pred_no": pred_c["no"],
                    "n_y1_yes": y1_c["yes"], "n_y1_no": y1_c["no"],
                    "n_qtypes": len(qtype_c),
                    "mean_bce": round(float(np.mean([meta[p]["bce"] for p in sub_k])), 4),
                    "mean_R": round(float(np.mean([meta[p]["R"] for p in sub_k])), 4),
                    "mean_absB": round(float(np.mean([meta[p]["absB"] for p in sub_k])), 4),
                })
        subsets_out[str(sd)] = subsets_sd
        pair_orders_out[str(sd)] = orders_sd
        print(f"  [s{sd}] elig={len(elig_pairs)}, elig_uniq_imgs={elig_uniq_imgs}, ok_all_draws={all_feasible}", flush=True)

    if feas_rows:
        with open(os.path.join(P, "A4_1E_FEASIBILITY_TABLE.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(feas_rows[0].keys())); w.writeheader(); w.writerows(feas_rows)

    sched_sha = None
    if all_feasible:
        out_path = os.path.join(OUT_PRIV, "a4_1e_subsets_and_schedules_private.json")
        json.dump({
            "a4_1c_subsets_sha256": sub1c_sha,
            "bg_qids": bg_qids,
            "bg_schedules": sub1c["bg_schedules"],
            "subsets": subsets_out,
            "pair_orders": pair_orders_out,
        }, open(out_path, "w"))
        sched_sha = sha256_file(out_path)

    rcpt = {
        "schema_version": "paper_a_a4_1e_feasibility_receipt_v1",
        "stage": "A4-1E",
        "status": "A4_1E_FEASIBLE_AND_FROZEN" if all_feasible else "A4_1E_FEASIBILITY_FAILED_STOP",
        "date": "2026-12-31",
        "generated_by": "acmmm/paper_a/a4_1e_feasibility.py",
        "script_sha256": sha256_file(__file__),
        "a4_1c_subsets_sha256": sub1c_sha,
        "cpu_only": True,
        "zero_a4_production_imports": True,
        "probe_dev_outcomes_accessed": False,
        "all_seeds_draws_feasible_1024": all_feasible,
        "private_subsets_and_schedules_sha256": sched_sha,
        "n_feasibility_rows": len(feas_rows),
        "elapsed_s": round(time.time() - t0, 2),
    }
    json.dump(rcpt, open(os.path.join(R, "A4_1E_FEASIBILITY_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A4-1E FEASIBILITY: all_feasible={all_feasible}, sched_sha={sched_sha}, elapsed={rcpt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
