"""A4-1C Tasks 1, 2 & 3 — Candidate-only feasibility gate, exact matching & schedule freeze.

ZERO A4 production imports. CPU-only. ZERO probe or development outcome access.
If any seed cannot support 128 image-disjoint exact-stratum matched pairs with max|SMD|<=0.10,
records FEASIBILITY_FAILED and exits cleanly without generating training schedules.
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
from scipy.optimize import linear_sum_assignment
from scipy.special import erf
import torch

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
A40_RAW = os.path.join(DATA, "paper_a-a4_0", "raw_meta")
A41A_MAN = os.path.join(DATA, "paper_a-a4_1a", "a4_1a_manifests_seed42_private.json")
A41B = os.path.join(DATA, "paper_a-a4_1b")
CKPT_DIR = os.path.join(A41B, "checkpoints")
OUT_PRIV = os.path.join(DATA, "paper_a-a4_1c")

SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = [0, 1, 2]
BUDGET = 128
TIE_TOL = 1e-6
MAX_SMD = 0.10
UPDATES = 160
BATCH_PAIRS = 32
BATCH_BG = 64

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
    "somebodyd've": "somebody'd've", "somebody'dve": "somebody'd've", "somebodyll": "somebody'll",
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
    "yall'd've": "y'all'd've", "y'alld've": "y'all'd've", "y'all'dve": "y'all'd've",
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


def select_image_disjoint(items: list[int], pair_imgs: dict[int, tuple[int, int]], k: int, rng: np.random.Generator) -> list[int]:
    order = rng.permutation(len(items))
    used_imgs = set()
    chosen = []
    for idx in order:
        p = items[int(idx)]
        i1, i2 = pair_imgs[p]
        if i1 in used_imgs or i2 in used_imgs:
            continue
        used_imgs.add(i1)
        used_imgs.add(i2)
        chosen.append(p)
        if len(chosen) == k:
            break
    return chosen


def compute_smd(cov_o: np.ndarray, cov_r: np.ndarray, pooled_sd: np.ndarray) -> dict[str, float]:
    names = ["ep10_mean_bce", "abs_B", "log1p_bg_q_freq"]
    out = {}
    for j, nm in enumerate(names):
        if pooled_sd[j] == 0.0:
            continue
        out[nm] = float((cov_o[:, j].mean() - cov_r[:, j].mean()) / pooled_sd[j])
    return out


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_PRIV, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    ir = {int(k): v for k, v in json.load(open(A41A_MAN))["B40"].items()}
    vocab = json.load(open(os.path.join(A41B, "b40_s42_bg_vocab3000_private.json")))
    v2i = {w: i for i, w in enumerate(vocab)}
    assert "yes" in v2i and "no" in v2i
    v_npz = np.load(os.path.join(A41B, "clip_vitb16_images_fp16_private.npz"), allow_pickle=False)
    img_idx = {int(iid): i for i, iid in enumerate(v_npz["image_ids"])}
    V_all = v_npz["embeddings"].astype(np.float32)
    q_list = json.load(open(os.path.join(A41B, "clip_norm_questions_index_private.json")))
    q_idx = {s: i for i, s in enumerate(q_list)}
    Q_all = np.load(os.path.join(A41B, "clip_vitb16_q_embs_fp16_private.npy")).astype(np.float32)

    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Questions_Train_mscoco.zip")) as zf:
        qs = json.loads(zf.read("v2_OpenEnded_mscoco_train2014_questions.json"))["questions"]
    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Annotations_Train_mscoco.zip")) as zf:
        anns = json.loads(zf.read("v2_mscoco_train2014_annotations.json"))["annotations"]
    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Complementary_Pairs_Train_mscoco.zip")) as zf:
        pairs = json.loads(zf.read("v2_mscoco_train2014_complementary_pairs.json"))

    q_by_id = {int(q["question_id"]): q for q in qs}
    a_by_id = {int(a["question_id"]): a for a in anns}
    bg_qids = sorted(qid for qid, q in q_by_id.items() if ir[int(q["image_id"])] == "background")
    bg_q_freq = collections.Counter(norm_q(q_by_id[q]["question"]) for q in bg_qids)

    # Candidate-only normalization & eligibility (ZERO probe/dev outcome access!)
    nc = {}
    ans_cnts = {}
    modal, mcnt, uniq = {}, {}, {}
    cand_qids = [qid for qid, q in q_by_id.items() if ir[int(q["image_id"])] == "candidate"]
    for qid in cand_qids:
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

    n_cp = len(cand_pairs)
    vi1 = np.array([img_idx[int(q_by_id[p[0]]["image_id"])] for p in cand_pairs], dtype=np.int64)
    qi1 = np.array([q_idx[norm_q(q_by_id[p[0]]["question"])] for p in cand_pairs], dtype=np.int64)
    vi2 = np.array([img_idx[int(q_by_id[p[1]]["image_id"])] for p in cand_pairs], dtype=np.int64)
    qi2 = np.array([q_idx[norm_q(q_by_id[p[1]]["question"])] for p in cand_pairs], dtype=np.int64)
    pair_imgs = {i: (int(q_by_id[p[0]]["image_id"]), int(q_by_id[p[1]]["image_id"])) for i, p in enumerate(cand_pairs)}
    y1_w = [modal[p[0]] for p in cand_pairs]
    y2_w = [modal[p[1]] for p in cand_pairs]
    is_yn_pair = np.array([
        (a_by_id[p[0]]["answer_type"] == "yes/no" and a_by_id[p[1]]["answer_type"] == "yes/no" and {y1_w[i], y2_w[i]} == {"yes", "no"})
        for i, p in enumerate(cand_pairs)
    ], dtype=bool)
    qtype = [a_by_id[p[0]]["question_type"] for p in cand_pairs]
    log_bg_qf = np.array([math.log1p(bg_q_freq[norm_q(q_by_id[p[0]]["question"])]) for p in cand_pairs], dtype=np.float64)

    # Precompute target rows for eligible yes/no candidate pairs (fast BCE)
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
    yn_map = {int(i): k for k, i in enumerate(yn_pos)}

    feas_rows = []
    seed_cats = {}
    all_seed_subsets = {}
    all_feasible = True

    for sd in SEEDS:
        ck = torch.load(os.path.join(CKPT_DIR, f"MUL__s{sd}__ep10.pt"), map_location="cpu")
        w = {k: v.numpy().astype(np.float32, copy=False) for k, v in ck["state_dict"].items()}

        # Forward only on yes/no {yes,no} candidate pairs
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
        # Verify exact reconstruction
        assert np.max(np.abs((B_arr + R_arr) - d1)) <= 1e-12
        assert np.max(np.abs((B_arr - R_arr) - d2)) <= 1e-12
        # Verify bidir ranking R > |B| + tol equivalence to d1 > tol & -d2 > tol
        assert np.array_equal((d1 > TIE_TOL) & (-d2 > TIE_TOL), R_arr > np.abs(B_arr) + TIE_TOL)

        # Primary eligible pool: same top-1 pred, exactly one correct endpoint
        cats = {}
        elig_ov, elig_rv, elig_all = [], [], []
        cat_counts_all_yn = collections.Counter()
        cat_counts_elig = collections.Counter()
        for k, p_idx in enumerate(yn_pos):
            pw1, pw2 = vocab[int(pred1[k])], vocab[int(pred2[k])]
            c1_ok = (pw1 == y1_w[int(p_idx)])
            c2_ok = (pw2 == y2_w[int(p_idx)])
            if c1_ok and c2_ok:
                cat = "MASTERED"
            elif (d1[k] > TIE_TOL) and (-d2[k] > TIE_TOL):
                cat = "COMPETITOR"
            elif R_arr[k] > TIE_TOL:
                cat = "OVERRIDE"
            elif R_arr[k] < -TIE_TOL:
                cat = "REVERSE"
            else:
                cat = "NEUTRAL"
            cat_counts_all_yn[cat] += 1
            if (pw1 == pw2) and (c1_ok != c2_ok):
                cats[int(p_idx)] = cat
                cat_counts_elig[cat] += 1
                elig_all.append(int(p_idx))
                if cat == "OVERRIDE":
                    elig_ov.append(int(p_idx))
                elif cat == "REVERSE":
                    elig_rv.append(int(p_idx))
        seed_cats[sd] = dict(cats)

        # Build covariate matrix on eligible OVERRIDE u REVERSE (pooled SD!)
        pool_or = elig_ov + elig_rv
        cov_raw = np.array([[bce_m[yn_map[i]], abs(B_arr[yn_map[i]]), log_bg_qf[i]] for i in pool_or], dtype=np.float64)
        pooled_sd = cov_raw.std(axis=0, ddof=0)
        cov_by_i = {i: cov_raw[idx] for idx, i in enumerate(pool_or)}
        active_cols = [j for j in range(3) if pooled_sd[j] > 0.0]

        # Exact minimum-cost 1:1 matching within (pred_word, question_type) strata
        strata_o = collections.defaultdict(list)
        strata_r = collections.defaultdict(list)
        for i in elig_ov:
            strata_o[(vocab[int(pred1[yn_map[i]])], qtype[i])].append(i)
        for i in elig_rv:
            strata_r[(vocab[int(pred1[yn_map[i]])], qtype[i])].append(i)

        matched_pairs = []
        caliper = 0.2 * math.sqrt(len(active_cols))
        for sk in sorted(set(strata_o.keys()) & set(strata_r.keys())):
            os_l, rs_l = strata_o[sk], strata_r[sk]
            Co = np.array([[cov_by_i[i][j] / pooled_sd[j] for j in active_cols] for i in os_l], dtype=np.float64)
            Cr = np.array([[cov_by_i[i][j] / pooled_sd[j] for j in active_cols] for i in rs_l], dtype=np.float64)
            dist = np.sqrt(np.sum((Co[:, None, :] - Cr[None, :, :]) ** 2, axis=-1))
            ri, ci = linear_sum_assignment(dist)
            for a, b in zip(ri, ci):
                if float(dist[a, b]) <= caliper:
                    matched_pairs.append((os_l[int(a)], rs_l[int(b)]))

        # Draw 3 deterministic image-disjoint subsets of BUDGET matched pairs per seed
        subsets_sd = {}
        seed_ok = (len(matched_pairs) >= BUDGET and len(elig_ov) >= BUDGET and len(elig_rv) >= BUDGET)
        max_smd_seen = 0.0
        for dr in DRAWS:
            rng = np.random.default_rng(seed=sd * 100 + dr)
            ok_m = False
            mo_l, mr_l, smd = [], [], {}
            for attempt in range(200):
                order = rng.permutation(len(matched_pairs))
                used_m = set()
                m_sel = []
                for idx in order:
                    oi, ri_p = matched_pairs[int(idx)]
                    imgs = pair_imgs[oi] + pair_imgs[ri_p]
                    if len(set(imgs)) < 4 or any(im in used_m for im in imgs):
                        continue
                    used_m.update(imgs)
                    m_sel.append((oi, ri_p))
                    if len(m_sel) == BUDGET:
                        break
                if len(m_sel) != BUDGET:
                    continue
                cand_mo = [x[0] for x in m_sel]
                cand_mr = [x[1] for x in m_sel]
                cand_smd = compute_smd(np.array([cov_by_i[i] for i in cand_mo]), np.array([cov_by_i[i] for i in cand_mr]), pooled_sd)
                msmd = max(abs(v) for v in cand_smd.values()) if cand_smd else 0.0
                if msmd <= MAX_SMD:
                    mo_l, mr_l, smd, ok_m = cand_mo, cand_mr, cand_smd, True
                    max_smd_seen = max(max_smd_seen, msmd)
                    break
            seed_ok = seed_ok and ok_m

            # Other arms (image-disjoint within subset)
            yrand = select_image_disjoint(elig_all, pair_imgs, BUDGET, rng)
            yov = select_image_disjoint(elig_ov, pair_imgs, BUDGET, rng)
            yrv = select_image_disjoint(elig_rv, pair_imgs, BUDGET, rng)
            # Deterministic Y-LOSS (highest initial mean BCE, image-disjoint)
            loss_order = sorted(elig_all, key=lambda i: (-bce_m[yn_map[i]], cand_pairs[i][0], cand_pairs[i][1]))
            used_l, yloss = set(), []
            for i in loss_order:
                i1, i2 = pair_imgs[i]
                if i1 in used_l or i2 in used_l:
                    continue
                used_l.add(i1); used_l.add(i2)
                yloss.append(i)
                if len(yloss) == BUDGET:
                    break

            subsets_sd[f"d{dr}"] = {
                "Y-RANDOM": [list(cand_pairs[i]) for i in yrand],
                "Y-OVERRIDE": [list(cand_pairs[i]) for i in yov],
                "Y-REVERSE": [list(cand_pairs[i]) for i in yrv],
                "Y-MATCH-O": [list(cand_pairs[i]) for i in mo_l],
                "Y-MATCH-R": [list(cand_pairs[i]) for i in mr_l],
                "Y-LOSS": [list(cand_pairs[i]) for i in yloss],
                "smd_match": smd,
                "ok_match": ok_m,
            }
        all_feasible = all_feasible and seed_ok
        all_seed_subsets[str(sd)] = subsets_sd

        feas_rows.append({
            "seed": sd,
            "n_yn_cand_pairs": n_yn,
            "all_MASTERED": cat_counts_all_yn["MASTERED"],
            "all_COMPETITOR": cat_counts_all_yn["COMPETITOR"],
            "all_OVERRIDE": cat_counts_all_yn["OVERRIDE"],
            "all_REVERSE": cat_counts_all_yn["REVERSE"],
            "all_NEUTRAL": cat_counts_all_yn["NEUTRAL"],
            "elig_total": len(elig_all),
            "elig_OVERRIDE": len(elig_ov),
            "elig_REVERSE": len(elig_rv),
            "elig_NEUTRAL": cat_counts_elig["NEUTRAL"],
            "matched_pool_size": len(matched_pairs),
            "max_abs_smd_across_draws": round(max_smd_seen, 6),
            "seed_feasible_128": seed_ok,
        })
        print(f"  [s{sd}] elig={len(elig_all)} (OV={len(elig_ov)}, RV={len(elig_rv)}), matched_pool={len(matched_pairs)}, max|SMD|={max_smd_seen:.4f}, ok={seed_ok}", flush=True)

    # Cross-seed category overlap for eligible OVERRIDE / REVERSE
    ov_sets = {sd: {i for i, c in seed_cats[sd].items() if c == "OVERRIDE"} for sd in SEEDS}
    rv_sets = {sd: {i for i, c in seed_cats[sd].items() if c == "REVERSE"} for sd in SEEDS}
    el_sets = {sd: set(seed_cats[sd].keys()) for sd in SEEDS}
    overlap = {
        "elig_all_5": len(set.intersection(*el_sets.values())),
        "elig_union": len(set.union(*el_sets.values())),
        "override_all_5": len(set.intersection(*ov_sets.values())),
        "override_union": len(set.union(*ov_sets.values())),
        "reverse_all_5": len(set.intersection(*rv_sets.values())),
        "reverse_union": len(set.union(*rv_sets.values())),
    }

    with open(os.path.join(P, "A4_1C_FEASIBILITY_TABLE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(feas_rows[0].keys())); w.writeheader(); w.writerows(feas_rows)

    # If feasible, freeze deterministic schedules for all 85 runs (shared BG64 + independent extra BG64 for REPLAY!)
    sched_sha = None
    if all_feasible:
        bg_schedules = {}
        pair_orders = {}
        for sd in SEEDS:
            rng_bg = np.random.default_rng(seed=sd * 1000 + 7)
            bg_main = [rng_bg.permutation(len(bg_qids))[:BATCH_BG].tolist() for _ in range(UPDATES)]
            rng_bg2 = np.random.default_rng(seed=sd * 1000 + 13)
            bg_extra = [rng_bg2.permutation(len(bg_qids))[:BATCH_BG].tolist() for _ in range(UPDATES)]
            bg_schedules[str(sd)] = {"bg_main_64": bg_main, "bg_extra_64": bg_extra}
            # Shuffled complete-pair cycles without replacement (4 cycles x 32 pairs = 128 per cycle -> 5 cycles for 160 updates)
            pair_orders[str(sd)] = {}
            for dr in DRAWS:
                rng_p = np.random.default_rng(seed=sd * 10000 + dr * 100 + 99)
                seq = []
                for _ in range((UPDATES * BATCH_PAIRS + BUDGET - 1) // BUDGET):
                    seq.extend(rng_p.permutation(BUDGET).tolist())
                pair_orders[str(sd)][f"d{dr}"] = seq[:UPDATES * BATCH_PAIRS]
        sub_path = os.path.join(OUT_PRIV, "a4_1c_subsets_and_schedules_private.json")
        json.dump({"bg_qids": bg_qids, "subsets": all_seed_subsets, "bg_schedules": bg_schedules, "pair_orders": pair_orders}, open(sub_path, "w"))
        sched_sha = sha256_file(sub_path)

    rcpt = {
        "schema_version": "paper_a_a4_1c_feasibility_receipt_v1",
        "status": "A4_1C_FEASIBLE_AND_FROZEN" if all_feasible else "A4_1C_FEASIBILITY_FAILED_STOP",
        "date": "2026-12-31",
        "generated_by": "acmmm/paper_a/a4_1c_feasibility.py",
        "script_sha256": sha256_file(__file__),
        "cpu_only": True,
        "elapsed_s": round(time.time() - t0, 2),
        "all_seeds_feasible_128": all_feasible,
        "budget_pairs": BUDGET,
        "max_abs_smd_threshold": MAX_SMD,
        "per_seed_summary": feas_rows,
        "cross_seed_overlap": overlap,
        "private_subsets_and_schedules_sha256": sched_sha,
        "probe_dev_outcomes_accessed": False,
    }
    json.dump(rcpt, open(os.path.join(R, "A4_1C_FEASIBILITY_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A4-1C FEASIBILITY: all_feasible={all_feasible}, sched_sha={sched_sha}, elapsed={rcpt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
