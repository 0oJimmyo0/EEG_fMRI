"""A5-0A Task 2 — Outcome-Blind Natural VQA Semantic Transfer Feasibility.

ZERO A4 production imports. CPU-only. Strictly outcome-blind:
- ZERO probe predictions, ZERO probe correctness, ZERO development/val/test access.
- Uses ONLY authorized background/candidate/probe annotations, candidate-only MUL ep10
  eligibility (matching A4-1C/1E), and frozen A4-1E subset manifests.
- Applies frozen deterministic lexical proxy rules (NOT semantic ground truth).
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
A41E = os.path.join(DATA, "paper_a-a4_1e")
OUT_PRIV = os.path.join(DATA, "paper_a-a5_0a")

SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = [0, 1, 2]
ALL_KS = [128, 256, 512, 1024]
TIE_TOL = 1e-6

OFF_CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've", "couldnt": "couldn't",
    "didnt": "didn't", "doesnt": "doesn't", "dont": "don't", "hadnt": "hadn't", "hasnt": "hasn't",
    "havent": "haven't", "hes": "he's", "isnt": "isn't", "itll": "it'll", "let's": "let's",
    "mightnt": "mightn't", "mustnt": "mustn't", "neednt": "needn't", "oclock": "o'clock", "shant": "shan't",
    "she's": "she's", "shouldnt": "shouldn't", "thats": "that's", "theres": "there's", "theyre": "they're",
    "theyve": "they've", "wasnt": "wasn't", "weve": "we've", "werent": "weren't", "whats": "what's",
    "whos": "who's", "wont": "won't", "wouldnt": "wouldn't", "youre": "you're", "youve": "you've",
    "hed": "he'd", "howd": "how'd", "howll": "how'll", "hows": "how's", "Im": "I'm", "Ive": "I've",
    "itd": "it'd", "maam": "ma'am", "mightve": "might've", "mustve": "must've", "oughtnt": "oughtn't",
    "thered": "there'd", "therere": "there're", "theyd": "they'd", "theyll": "they'll", "twas": "'twas",
    "whatll": "what'll", "whatre": "what're", "whatve": "what've", "whens": "when's", "whered": "where'd",
    "wheres": "where's", "whereve": "where've", "whod": "who'd", "wholl": "who'll", "whove": "who've",
    "whyll": "why'll", "whyre": "why're", "whys": "why's", "yall": "y'all", "youd": "you'd", "youll": "you'll",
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


def mul_fwd_np(v: np.ndarray, q: np.ndarray, sd: dict) -> np.ndarray:
    hv = gelu_np(ln_np(v @ sd["pv.weight"].numpy().T + sd["pv.bias"].numpy(), sd["lnv.weight"].numpy(), sd["lnv.bias"].numpy()))
    hq = gelu_np(ln_np(q @ sd["pq.weight"].numpy().T + sd["pq.bias"].numpy(), sd["lnq.weight"].numpy(), sd["lnq.bias"].numpy()))
    z = np.concatenate([hv, hq, hv * hq], axis=-1)
    return z @ sd["cls.weight"].numpy().T + sd["cls.bias"].numpy()


def greedy_img_disjoint(plist: list[tuple[int, int]], pair_imgs: dict) -> int:
    used = set(); n = 0
    for p in sorted(plist):
        i1, i2 = pair_imgs[p]
        if i1 in used or i2 in used:
            continue
        used.add(i1); used.add(i2); n += 1
    return n


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_PRIV, exist_ok=True)
    rules = json.load(open(os.path.join(P, "A5_0A_FROZEN_RULES.json")))["task2_lexical_proxy_rules"]
    priority = rules["priority_order"]
    compiled = {k: re.compile(v) for k, v in rules["patterns"].items()}

    def classify_q(nq: str) -> tuple[str, bool, list[str]]:
        hits = [cat for cat in priority if cat in compiled and compiled[cat].search(nq) is not None]
        if not hits:
            return "other_ambiguous", False, []
        return hits[0], (len(hits) > 1), hits

    sub_e = json.load(open(os.path.join(A41E, "a4_1e_subsets_and_schedules_private.json")))
    ir = {int(k): v for k, v in json.load(open(A41A_MAN))["B40"].items()}
    vocab = json.load(open(os.path.join(A41B, "b40_s42_bg_vocab3000_private.json")))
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
    q_to_img = {qid: int(q["image_id"]) for qid, q in q_by_id.items()}
    q_norm = {qid: norm_q(q["question"]) for qid, q in q_by_id.items() if ir[q_to_img[qid]] in ("background", "candidate", "probe")}
    bg_q_set = {q_norm[int(q)] for q in sub_e["bg_qids"]}

    # Modal answers for authorized background/candidate/probe ONLY
    nc, modal, mcnt, uniq = {}, {}, {}, {}
    for qid in q_norm:
        if ir[q_to_img[qid]] == "background":
            continue
        c = collections.Counter()
        for x in a_by_id[qid]["answers"]:
            ra = x["answer"]
            if ra not in nc:
                nc[ra] = off_norm_ans(ra)
            c[nc[ra]] += 1
        t2 = c.most_common(2)
        modal[qid], mcnt[qid] = t2[0][0], t2[0][1]
        uniq[qid] = (len(t2) == 1 or t2[0][1] > t2[1][1])

    seen_e, cand_yn, probe_yn, cand_all, probe_all = set(), [], [], [], []
    pair_imgs = {}
    for q1, q2 in pairs:
        q1, q2 = int(q1), int(q2); ek = (min(q1, q2), max(q1, q2))
        if ek in seen_e: continue
        seen_e.add(ek)
        r1, r2 = ir[q_to_img[q1]], ir[q_to_img[q2]]
        if r1 != r2 or r1 not in ("candidate", "probe"):
            continue
        if not (uniq[q1] and uniq[q2] and mcnt[q1] >= 7 and mcnt[q2] >= 7 and modal[q1] != modal[q2]):
            continue
        pair_imgs[ek] = (q_to_img[q1], q_to_img[q2])
        is_yn = (a_by_id[q1]["answer_type"] == "yes/no" and a_by_id[q2]["answer_type"] == "yes/no" and {modal[q1], modal[q2]} == {"yes", "no"})
        if r1 == "candidate":
            cand_all.append(ek)
            if is_yn: cand_yn.append(ek)
        else:
            probe_all.append(ek)
            if is_yn: probe_yn.append(ek)
    cand_yn.sort(); probe_yn.sort()

    # Inventory by official answer_type and question_type (top entries)
    inv_rows = []
    for role_nm, plist in (("candidate_yn", cand_yn), ("probe_yn", probe_yn), ("candidate_all", cand_all), ("probe_all", probe_all)):
        nqs = {q_norm[p[0]] for p in plist}
        pfxs = {" ".join(q_norm[p[0]].split()[:2]) for p in plist}
        imgs = {im for p in plist for im in pair_imgs[p]}
        in_bg = sum(1 for p in plist if q_norm[p[0]] in bg_q_set)
        inv_rows.append({
            "split_slice": role_nm, "n_pairs": len(plist), "n_uniq_imgs": len(imgs),
            "n_uniq_norm_q": len(nqs), "n_uniq_2w_prefix": len(pfxs),
            "n_q_in_bg": in_bg, "frac_q_in_bg": round(in_bg / max(1, len(plist)), 4),
            "img_disjoint_cap": greedy_img_disjoint(plist, pair_imgs),
        })
    with open(os.path.join(P, "A5_0A_TASK2_INVENTORY.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(inv_rows[0].keys())); w.writeheader(); w.writerows(inv_rows)

    # Candidate-only eligibility per seed (ZERO probe predictions/correctness!)
    vi1 = np.array([img_idx[pair_imgs[p][0]] for p in cand_yn], dtype=np.int64)
    qi1 = np.array([q_idx[q_norm[p[0]]] for p in cand_yn], dtype=np.int64)
    vi2 = np.array([img_idx[pair_imgs[p][1]] for p in cand_yn], dtype=np.int64)
    qi2 = np.array([q_idx[q_norm[p[1]]] for p in cand_yn], dtype=np.int64)
    y1_w = [modal[p[0]] for p in cand_yn]; y2_w = [modal[p[1]] for p in cand_yn]
    elig_by_sd = {}
    for sd in SEEDS:
        ck = torch.load(os.path.join(CKPT_1B, f"MUL__s{sd}__ep10.pt"), map_location="cpu")["state_dict"]
        s1 = mul_fwd_np(V_all[vi1], Q_all[qi1], ck); s2 = mul_fwd_np(V_all[vi2], Q_all[qi2], ck)
        p1, p2 = np.argmax(s1, -1), np.argmax(s2, -1)
        elig_by_sd[sd] = [cand_yn[i] for i in range(len(cand_yn)) if (vocab[int(p1[i])] == y1_w[i]) != (vocab[int(p2[i])] == y2_w[i]) and vocab[int(p1[i])] == vocab[int(p2[i])]]

    # Classify candidate & probe yes/no pairs deterministically (outcome-blind!)
    cand_q_set = {q_norm[p[0]] for p in cand_yn}
    cand_cat_map = {}
    probe_cat_map = {}
    cand_multi = {}
    probe_multi = {}
    examples_priv = {c: {"candidate": [], "probe": []} for c in priority}
    for p in cand_yn:
        nq = q_norm[p[0]]; cat, mm, hits = classify_q(nq)
        cand_cat_map[p] = cat; cand_multi[p] = mm
        if len(examples_priv[cat]["candidate"]) < 15:
            examples_priv[cat]["candidate"].append({"pair": list(p), "norm_q": nq, "hits": hits, "qtype": a_by_id[p[0]]["question_type"]})
    for p in probe_yn:
        nq = q_norm[p[0]]; cat, mm, hits = classify_q(nq)
        probe_cat_map[p] = cat; probe_multi[p] = mm
        if len(examples_priv[cat]["probe"]) < 15:
            examples_priv[cat]["probe"].append({"pair": list(p), "norm_q": nq, "hits": hits, "qtype": a_by_id[p[0]]["question_type"]})
    json.dump(examples_priv, open(os.path.join(OUT_PRIV, "lexical_category_examples_private.json"), "w"), indent=2)

    cat_rows = []
    for cat in priority:
        cp = [p for p in cand_yn if cand_cat_map[p] == cat]
        pp = [p for p in probe_yn if probe_cat_map[p] == cat]
        cp_strict = [p for p in cp if not cand_multi[p]]
        pp_strict = [p for p in pp if not probe_multi[p]]
        cand_qs = {q_norm[p[0]] for p in cp}
        probe_qs = {q_norm[p[0]] for p in pp}
        exact_ov_q = len(cand_qs & probe_qs)
        pp_uns_cand = [p for p in pp if q_norm[p[0]] not in cand_q_set]
        pp_uns_all = [p for p in pp if q_norm[p[0]] not in cand_q_set and q_norm[p[0]] not in bg_q_set]
        cand_y1_yes = sum(1 for p in cp if modal[p[0]] == "yes")
        probe_y1_yes = sum(1 for p in pp if modal[p[0]] == "yes")
        elig_cnts = []
        elig_caps = []
        for sd in SEEDS:
            el_c = [p for p in elig_by_sd[sd] if cand_cat_map[p] == cat]
            elig_cnts.append(len(el_c))
            elig_caps.append(greedy_img_disjoint(el_c, pair_imgs))
        min_cap = min(elig_caps)
        n_p = len(pp)
        cat_rows.append({
            "category_lexical_proxy": cat,
            "cand_yn_pairs": len(cp), "cand_strict_single_match": len(cp_strict),
            "cand_img_disjoint_cap": greedy_img_disjoint(cp, pair_imgs),
            "cand_uniq_q": len(cand_qs),
            "cand_y1_yes_frac": round(cand_y1_yes / max(1, len(cp)), 4),
            "probe_yn_pairs": n_p, "probe_strict_single_match": len(pp_strict),
            "probe_img_disjoint_cap": greedy_img_disjoint(pp, pair_imgs),
            "probe_uniq_q": len(probe_qs),
            "probe_y1_yes_frac": round(probe_y1_yes / max(1, n_p), 4),
            "exact_q_overlap_cand_probe": exact_ov_q,
            "probe_unseen_vs_cand": len(pp_uns_cand),
            "probe_unseen_vs_cand_bg": len(pp_uns_all),
            "elig_min_5s": min(elig_cnts), "elig_max_5s": max(elig_cnts),
            "elig_cap_min_5s": min_cap, "elig_cap_mean_5s": round(float(np.mean(elig_caps)), 1),
            "feas_corr_32": min_cap >= 32, "feas_corr_64": min_cap >= 64, "feas_corr_128": min_cap >= 128,
            "feas_probe_50": n_p >= 50, "feas_probe_100": n_p >= 100, "feas_probe_200": n_p >= 200,
            "feas_uns_probe_50": len(pp_uns_all) >= 50, "feas_uns_probe_100": len(pp_uns_all) >= 100,
        })
    with open(os.path.join(P, "A5_0A_TASK2_CATEGORIES.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cat_rows[0].keys())); w.writeheader(); w.writerows(cat_rows)

    # Coverage of each category across existing A4-1E k128/256/512/1024 subsets
    cov_rows = []
    for ksz in ALL_KS:
        for cat in priority:
            vals = []
            for sd in SEEDS:
                for dr in DRAWS:
                    pl = [tuple(int(x) for x in p) for p in sub_e["subsets"][str(sd)][f"d{dr}"][f"k{ksz}"]]
                    vals.append(sum(1 for p in pl if cand_cat_map[p] == cat))
            cov_rows.append({
                "k": ksz, "category_lexical_proxy": cat,
                "mean_count": round(float(np.mean(vals)), 2),
                "mean_frac": round(float(np.mean(vals)) / ksz, 4),
                "min_count": int(min(vals)), "max_count": int(max(vals)),
            })
    with open(os.path.join(P, "A5_0A_TASK2_SUBSET_COVERAGE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cov_rows[0].keys())); w.writeheader(); w.writerows(cov_rows)

    # Cross-category exact-question overlap matrix check (always 0 for disjoint norm_q? Check!)
    cross_q_ov = 0
    for i, c1 in enumerate(priority):
        qs1 = {q_norm[p[0]] for p in cand_yn if cand_cat_map[p] == c1}
        for c2 in priority[i + 1:]:
            qs2 = {q_norm[p[0]] for p in cand_yn if cand_cat_map[p] == c2}
            cross_q_ov += len(qs1 & qs2)
    assert cross_q_ov == 0, "Deterministic function of norm_q must have zero cross-category exact-q overlap"

    # Official question_type & answer_type summary
    qt_cand = collections.Counter(a_by_id[p[0]]["question_type"] for p in cand_yn)
    qt_probe = collections.Counter(a_by_id[p[0]]["question_type"] for p in probe_yn)
    at_cand = collections.Counter(a_by_id[p[0]]["answer_type"] for p in cand_all)
    at_probe = collections.Counter(a_by_id[p[0]]["answer_type"] for p in probe_all)

    rcpt = {
        "schema_version": "paper_a_a5_0a_task2_receipt_v1",
        "stage": "A5-0A",
        "task": "TASK_2_OUTCOME_BLIND_SEMANTIC_FEASIBILITY",
        "status": "A5_0A_TASK2_COMPLETE",
        "date": "2026-12-31",
        "generated_by": "acmmm/paper_a/a5_0a_task2_semantic_feasibility.py",
        "script_sha256": sha256_file(__file__),
        "cpu_only": True,
        "zero_a4_production_imports": True,
        "outcome_blind": True,
        "probe_predictions_accessed": False,
        "development_role_status": "UNOPENED_SEALED",
        "label_disclaimer": "Lexical proxies only, NOT semantic ground truth.",
        "answer_type_counts_cand_all": dict(at_cand),
        "answer_type_counts_probe_all": dict(at_probe),
        "top10_qtype_cand_yn": qt_cand.most_common(10),
        "top10_qtype_probe_yn": qt_probe.most_common(10),
        "cross_category_exact_q_overlap": cross_q_ov,
        "cand_yn_total": len(cand_yn),
        "probe_yn_total": len(probe_yn),
        "categories_summary": cat_rows,
        "elapsed_s": round(time.time() - t0, 2),
    }
    json.dump(rcpt, open(os.path.join(R, "A5_0A_TASK2_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A5-0A TASK 2: cand_yn={len(cand_yn)}, probe_yn={len(probe_yn)}, cross_q_ov={cross_q_ov}, elapsed={rcpt['elapsed_s']}s")


if __name__ == "__main__":
    main()
