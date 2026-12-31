"""A4-1B-R Standalone Scoring Repair, Full 120-Checkpoint Reconstruction & Failure Decomposition.

ZERO A4 production imports (re-implements pinned official vqaEval.py normalization verbatim
and includes A4-1B's norm_ans verbatim strictly for Task 1 diff diagnosis).
CPU-only. Authorized roles: background, candidate, probe. Development role stays UNOPENED.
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
CKPT_DIR = os.path.join(A41B, "checkpoints")
OUT_PRIV = os.path.join(DATA, "paper_a-a4_1b_r")

SEEDS = [42, 1027, 3407, 67, 666]
HEADS = ["QONLY", "IONLY", "ADD", "MUL"]
CKPT_EPOCHS = [1, 2, 4, 6, 8, 10]
VOCAB_K = 3000
TIE_TOL = 1e-6
TIE_GRID = [0.0, 1e-6, 1e-4, 1e-2]
CHUNK = 1024

# ---- Official pinned vqaEval.py (SHA f08edfcad5be...) verbatim normalization ----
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


def off_process_punct(in_text: str) -> str:
    out_text = in_text
    has_comma_num = COMMA_STRIP.search(in_text) is not None
    for p in PUNCT:
        if (p + " " in in_text or " " + p in in_text) or has_comma_num:
            out_text = out_text.replace(p, "")
        else:
            out_text = out_text.replace(p, " ")
    return PERIOD_STRIP.sub("", out_text)


def off_process_digit_article(in_text: str) -> str:
    out = []
    for w in in_text.lower().split():
        w = MANUAL_MAP.get(w, w)
        if w not in ARTICLES:
            out.append(w)
    for i, w in enumerate(out):
        if w in OFF_CONTRACTIONS:
            out[i] = OFF_CONTRACTIONS[w]
    return " ".join(out)


def off_norm_ans(ans: str) -> str:
    s = ans.replace("\n", " ").replace("\t", " ").strip()
    return off_process_digit_article(off_process_punct(s))


# ---- Historical A4-1B norm_ans verbatim (for Task 1 diff diagnosis ONLY) ----
B1_CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've", "couldnt": "couldn't",
    "didnt": "didn't", "doesnt": "doesn't", "dont": "don't", "hadnt": "hadn't", "hasnt": "hasn't",
    "havent": "haven't", "hes": "he's", "isnt": "isn't", "itll": "it'll", "let's": "let's",
    "mightnt": "mightn't", "mustnt": "mustn't", "neednt": "needn't", "oclock": "o'clock", "shant": "shan't",
    "she's": "she's", "shouldnt": "shouldn't", "thats": "that's", "theres": "there's", "theyre": "they're",
    "theyve": "they've", "wasnt": "wasn't", "weve": "we've", "werent": "weren't", "whats": "what's",
    "whos": "who's", "wont": "won't", "wouldnt": "wouldn't", "youre": "you're", "youve": "you've",
}


def b1_norm_ans(ans: str) -> str:
    s = ans.replace("\n", " ").replace("\t", " ").strip().lower()
    s = COMMA_STRIP.sub(r"\1\3", s)
    for p in PUNCT:
        s = s.replace(p, "" if ((p + " " in s or " " + p in s) or re.search(COMMA_STRIP, s)) else " ")
    s = PERIOD_STRIP.sub("", s)
    return " ".join(B1_CONTRACTIONS.get(MANUAL_MAP.get(w, w), MANUAL_MAP.get(w, w)) for w in s.split() if MANUAL_MAP.get(w, w) not in ARTICLES)


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower().rstrip("?.!")).strip()


def official_loo_score(pred: str, gt_answers_10: list[str]) -> float:
    """Explicit 10-subset leave-one-out official VQA accuracy."""
    accs = []
    for i in range(len(gt_answers_10)):
        c_other = sum(1 for j, a in enumerate(gt_answers_10) if j != i and a == pred)
        accs.append(min(1.0, c_other / 3.0))
    return float(sum(accs) / len(accs))


def official_loo_from_count(c: int) -> float:
    return float((c * min(1.0, max(0, c - 1) / 3.0) + (10 - c) * min(1.0, c / 3.0)) / 10.0)


def approx_vqa_score(c: int) -> float:
    return float(min(1.0, c / 3.0))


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


def prepare_weights_np(sd: dict) -> dict:
    return {k: v.numpy().astype(np.float32, copy=False) for k, v in sd.items()}


def head_fwd_np(v: np.ndarray, q: np.ndarray, w: dict, mode: str) -> np.ndarray:
    hv = gelu_np(ln_np(v @ w["pv.weight"].T + w["pv.bias"], w["lnv.weight"], w["lnv.bias"]))
    hq = gelu_np(ln_np(q @ w["pq.weight"].T + w["pq.bias"], w["lnq.weight"], w["lnq.bias"]))
    if mode == "QONLY":
        z = hq
    elif mode == "IONLY":
        z = hv
    elif mode == "ADD":
        z = np.concatenate([hv, hq], axis=-1)
    elif mode == "MUL":
        z = np.concatenate([hv, hq, hv * hq], axis=-1)
    else:
        raise ValueError(mode)
    return z @ w["cls.weight"].T + w["cls.bias"]


def bce_sum_np(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    # Stable BCEWithLogits summed over classes: max(x,0) - x*y + log(1 + exp(-|x|))
    return (np.maximum(logits, 0.0) - logits * targets + np.log1p(np.exp(-np.abs(logits)))).sum(axis=-1)


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_PRIV, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    # Verify explicit 10-subset leave-one-out parity across c = 0..10
    loo_check = {}
    for c in range(11):
        gt = ["yes"] * c + ["no"] * (10 - c)
        s_explicit = official_loo_score("yes", gt)
        s_formula = official_loo_from_count(c)
        s_soft = soft_target_val(c)
        assert abs(s_explicit - s_formula) <= 1e-12, f"c={c}: {s_explicit} vs {s_formula}"
        assert abs(s_explicit - s_soft) <= 1e-12, f"c={c}: {s_explicit} vs {s_soft}"
        loo_check[str(c)] = {
            "official_loo_explicit": s_explicit,
            "official_loo_formula": s_formula,
            "soft_target_val": s_soft,
            "approx_min_c_div_3": approx_vqa_score(c),
            "diff_approx_minus_official": approx_vqa_score(c) - s_explicit,
        }

    # Load raw metadata & role manifest (strictly background, candidate, probe ONLY)
    ir = {int(k): v for k, v in json.load(open(A41A_MAN))["B40"].items()}
    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Questions_Train_mscoco.zip")) as zf:
        qs = json.loads(zf.read("v2_OpenEnded_mscoco_train2014_questions.json"))["questions"]
    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Annotations_Train_mscoco.zip")) as zf:
        anns = json.loads(zf.read("v2_mscoco_train2014_annotations.json"))["annotations"]
    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Complementary_Pairs_Train_mscoco.zip")) as zf:
        pairs = json.loads(zf.read("v2_mscoco_train2014_complementary_pairs.json"))

    q_by_id = {int(q["question_id"]): q for q in qs}
    a_by_id = {int(a["question_id"]): a for a in anns}
    auth_qids = sorted(qid for qid, q in q_by_id.items() if ir[int(q["image_id"])] in ("background", "candidate", "probe"))
    bg_qids = sorted(qid for qid in auth_qids if ir[int(q_by_id[qid]["image_id"])] == "background")
    auth_qid_set = set(auth_qids)

    # ===== TASK 1: Normalization, modal, eligibility, vocab & soft-target diagnosis =====
    off_cache, b1_cache = {}, {}
    raw_diffs = {}
    ans_cnts_off, ans_cnts_b1 = {}, {}
    ans_list_off = {}
    modal_off, mcnt_off, uniq_off = {}, {}, {}
    modal_b1, mcnt_b1, uniq_b1 = {}, {}, {}
    cond_vs_uncond_raw_diff_qids = []
    n_ans_instances_checked = 0
    n_ans_instances_diff = 0

    for qid in auth_qids:
        a = a_by_id[qid]
        co, cb = collections.Counter(), collections.Counter()
        raw_stripped = []
        off_list = []
        for x in a["answers"]:
            ra = x["answer"]
            n_ans_instances_checked += 1
            rs = ra.replace("\n", " ").replace("\t", " ").strip()
            raw_stripped.append(rs)
            if ra not in off_cache:
                off_cache[ra] = off_norm_ans(ra)
                b1_cache[ra] = b1_norm_ans(ra)
                if off_cache[ra] != b1_cache[ra]:
                    raw_diffs[ra] = {"official": off_cache[ra], "a4_1b": b1_cache[ra]}
            no, nb = off_cache[ra], b1_cache[ra]
            if no != nb:
                n_ans_instances_diff += 1
            co[no] += 1
            cb[nb] += 1
            off_list.append(no)
        # Check vqaEval.py conditional rule (len(set(gtAnswers)) == 1) vs unconditional
        if len(set(raw_stripped)) == 1 and off_list[0] != raw_stripped[0]:
            cond_vs_uncond_raw_diff_qids.append(qid)
        ans_cnts_off[qid] = co
        ans_cnts_b1[qid] = cb
        ans_list_off[qid] = off_list
        t2o = co.most_common(2)
        modal_off[qid], mcnt_off[qid] = t2o[0][0], t2o[0][1]
        uniq_off[qid] = (len(t2o) == 1 or t2o[0][1] > t2o[1][1])
        t2b = cb.most_common(2)
        modal_b1[qid], mcnt_b1[qid] = t2b[0][0], t2b[0][1]
        uniq_b1[qid] = (len(t2b) == 1 or t2b[0][1] > t2b[1][1])

    modal_diff_qids = [qid for qid in auth_qids if (modal_off[qid] != modal_b1[qid] or mcnt_off[qid] != mcnt_b1[qid] or uniq_off[qid] != uniq_b1[qid])]
    bg_modal_diff_qids = [qid for qid in bg_qids if modal_off[qid] != modal_b1[qid]]

    # Recompute background vocab ordering
    vocab_saved = json.load(open(os.path.join(A41B, "b40_s42_bg_vocab3000_private.json")))
    bg_freq_off = collections.Counter(modal_off[qid] for qid in bg_qids)
    bg_freq_b1 = collections.Counter(modal_b1[qid] for qid in bg_qids)
    vocab_off = [w for w, _ in sorted(bg_freq_off.items(), key=lambda kv: (-kv[1], kv[0]))[:VOCAB_K]]
    vocab_b1 = [w for w, _ in sorted(bg_freq_b1.items(), key=lambda kv: (-kv[1], kv[0]))[:VOCAB_K]]
    vocab_order_diffs = [{"rank": i, "saved": vocab_saved[i], "official": vocab_off[i], "recomp_b1": vocab_b1[i]} for i in range(VOCAB_K) if vocab_saved[i] != vocab_off[i]]

    # Recompute background soft targets against saved vocab
    v2i_saved = {w: i for i, w in enumerate(vocab_saved)}
    soft_target_diff_qids = []
    for qid in bg_qids:
        t_off = {v2i_saved[a]: soft_target_val(c) for a, c in ans_cnts_off[qid].items() if a in v2i_saved}
        t_b1 = {v2i_saved[a]: soft_target_val(c) for a, c in ans_cnts_b1[qid].items() if a in v2i_saved}
        if t_off != t_b1:
            soft_target_diff_qids.append(qid)

    # Eligible complementary pairs (candidate & probe ONLY)
    seen_e = set()
    ep_off, ep_b1 = {"candidate": [], "probe": []}, {"candidate": [], "probe": []}
    for q1, q2 in pairs:
        q1, q2 = int(q1), int(q2)
        ek = (min(q1, q2), max(q1, q2))
        if ek in seen_e:
            continue
        seen_e.add(ek)
        if q1 not in auth_qid_set or q2 not in auth_qid_set:
            continue
        r1, r2 = ir[int(q_by_id[q1]["image_id"])], ir[int(q_by_id[q2]["image_id"])]
        if r1 != r2 or r1 not in ("candidate", "probe"):
            continue
        if uniq_off[q1] and uniq_off[q2] and mcnt_off[q1] >= 7 and mcnt_off[q2] >= 7 and modal_off[q1] != modal_off[q2]:
            ep_off[r1].append(ek)
        if uniq_b1[q1] and uniq_b1[q2] and mcnt_b1[q1] >= 7 and mcnt_b1[q2] >= 7 and modal_b1[q1] != modal_b1[q2]:
            ep_b1[r1].append(ek)

    elig_diff = {
        role: {
            "n_official": len(ep_off[role]),
            "n_a4_1b": len(ep_b1[role]),
            "only_in_official": len(set(ep_off[role]) - set(ep_b1[role])),
            "only_in_a4_1b": len(set(ep_b1[role]) - set(ep_off[role])),
        }
        for role in ("candidate", "probe")
    }

    training_diff_detected = bool(len(vocab_order_diffs) > 0 or len(soft_target_diff_qids) > 0 or vocab_saved != vocab_b1)
    norm_diff_detail = {
        "n_unique_raw_diff_strings": len(raw_diffs),
        "raw_diffs_sample_top50": dict(list(raw_diffs.items())[:50]),
        "n_ans_instances_checked": n_ans_instances_checked,
        "n_ans_instances_diff": n_ans_instances_diff,
        "modal_diff_qids_count": len(modal_diff_qids),
        "modal_diff_qids": modal_diff_qids[:200],
        "bg_modal_diff_qids_count": len(bg_modal_diff_qids),
        "bg_modal_diff_qids": bg_modal_diff_qids[:200],
        "vocab_order_diffs_count": len(vocab_order_diffs),
        "vocab_order_diffs": vocab_order_diffs,
        "soft_target_diff_qids_count": len(soft_target_diff_qids),
        "soft_target_diff_qids": soft_target_diff_qids[:200],
        "cond_vs_uncond_raw_diff_qids_count": len(cond_vs_uncond_raw_diff_qids),
        "elig_diff": elig_diff,
        "training_diff_detected": training_diff_detected,
    }
    json.dump(norm_diff_detail, open(os.path.join(OUT_PRIV, "norm_diff_details_private.json"), "w"), indent=2, sort_keys=True)
    print(
        f"TASK 1 DONE: raw_diff_strs={len(raw_diffs)}, ans_inst_diff={n_ans_instances_diff}/{n_ans_instances_checked}, "
        f"modal_diff={len(modal_diff_qids)}, bg_modal_diff={len(bg_modal_diff_qids)}, "
        f"vocab_diffs={len(vocab_order_diffs)}, soft_target_diffs={len(soft_target_diff_qids)}, "
        f"training_diff_detected={training_diff_detected}, elig_diff={elig_diff}",
        flush=True,
    )

    # ===== Load frozen CLIP caches =====
    v_npz = np.load(os.path.join(A41B, "clip_vitb16_images_fp16_private.npz"), allow_pickle=False)
    img_idx = {int(iid): i for i, iid in enumerate(v_npz["image_ids"])}
    V_all = v_npz["embeddings"].astype(np.float32)
    q_list = json.load(open(os.path.join(A41B, "clip_norm_questions_index_private.json")))
    q_idx = {s: i for i, s in enumerate(q_list)}
    Q_all = np.load(os.path.join(A41B, "clip_vitb16_q_embs_fp16_private.npy")).astype(np.float32)

    # Pre-index candidate, probe, background arrays (using official eligible pairs; also check saved vocab)
    eval_idx = {}
    for role in ("candidate", "probe"):
        plist = ep_off[role]
        q1s = [p[0] for p in plist]
        q2s = [p[1] for p in plist]
        uniq_qids = sorted(set(q1s) | set(q2s))
        uniq_q_pos = {qid: i for i, qid in enumerate(uniq_qids)}
        eval_idx[role] = {
            "pairs": plist,
            "q1s": q1s, "q2s": q2s,
            "vi1": np.array([img_idx[int(q_by_id[q]["image_id"])] for q in q1s], dtype=np.int64),
            "qi1": np.array([q_idx[norm_q(q_by_id[q]["question"])] for q in q1s], dtype=np.int64),
            "vi2": np.array([img_idx[int(q_by_id[q]["image_id"])] for q in q2s], dtype=np.int64),
            "qi2": np.array([q_idx[norm_q(q_by_id[q]["question"])] for q in q2s], dtype=np.int64),
            "y1_w": [modal_off[q] for q in q1s],
            "y2_w": [modal_off[q] for q in q2s],
            "y1_i": np.array([v2i_saved.get(modal_off[q], -1) for q in q1s], dtype=np.int64),
            "y2_i": np.array([v2i_saved.get(modal_off[q], -1) for q in q2s], dtype=np.int64),
            "at1": [a_by_id[q]["answer_type"] for q in q1s],
            "at2": [a_by_id[q]["answer_type"] for q in q2s],
            "uniq_qids": uniq_qids,
            "uniq_vi": np.array([img_idx[int(q_by_id[q]["image_id"])] for q in uniq_qids], dtype=np.int64),
            "uniq_qi": np.array([q_idx[norm_q(q_by_id[q]["question"])] for q in uniq_qids], dtype=np.int64),
            "uniq_pos": uniq_q_pos,
        }
        eval_idx[role]["both_inv"] = (eval_idx[role]["y1_i"] >= 0) & (eval_idx[role]["y2_i"] >= 0)

    # Background index for epoch-10 evaluation
    bg_vi = np.array([img_idx[int(q_by_id[q]["image_id"])] for q in bg_qids], dtype=np.int64)
    bg_qi = np.array([q_idx[norm_q(q_by_id[q]["question"])] for q in bg_qids], dtype=np.int64)
    bg_at = [a_by_id[q]["answer_type"] for q in bg_qids]
    bg_inv = np.array([modal_off[q] in v2i_saved for q in bg_qids], dtype=bool)

    # Candidate question recurrence (pair-count) for Task 4 cross-tabs
    cand_q_recur = collections.Counter(norm_q(q_by_id[p[0]]["question"]) for p in ep_off["candidate"])
    bg_q_recur = collections.Counter(norm_q(q_by_id[q]["question"]) for q in bg_qids)

    def score_role_from_preds(role: str, pred1: np.ndarray, pred2: np.ndarray, m1: np.ndarray, m2: np.ndarray, r_arr: np.ndarray, tol: float = TIE_TOL) -> dict:
        ei = eval_idx[role]
        n_p = len(ei["pairs"])
        both_inv = ei["both_inv"]
        y1_w, y2_w = ei["y1_w"], ei["y2_w"]
        q1s, q2s = ei["q1s"], ei["q2s"]
        at1, at2 = ei["at1"], ei["at2"]

        off_pair_scores = []
        app_pair_scores = []
        off_by_at = collections.defaultdict(list)
        app_by_at = collections.defaultdict(list)
        off_inv_scores = []
        uniq_off_s = {}
        uniq_app_s = {}
        uniq_at = {}

        both_top1 = one_top1 = none_top1 = same_p = 0
        # Failure decomp over both_inv
        cat_counts = {k: 0 for k in ("both_top1_correct", "same_pred_one_correct", "same_pred_neither_correct", "bidir_ok_top1_fail", "bidir_fail")}
        same_one_inv = same_none_inv = 0

        for i in range(n_p):
            p1, p2 = int(pred1[i]), int(pred2[i])
            pw1, pw2 = vocab_saved[p1], vocab_saved[p2]
            if pw1 == pw2:
                same_p += 1
            c1_ok = (pw1 == y1_w[i])
            c2_ok = (pw2 == y2_w[i])
            if c1_ok and c2_ok:
                both_top1 += 1
            elif c1_ok or c2_ok:
                one_top1 += 1
            else:
                none_top1 += 1

            s1_o = official_loo_score(pw1, ans_list_off[q1s[i]])
            s2_o = official_loo_score(pw2, ans_list_off[q2s[i]])
            s1_a = approx_vqa_score(ans_cnts_b1[q1s[i]].get(pw1, 0))
            s2_a = approx_vqa_score(ans_cnts_b1[q2s[i]].get(pw2, 0))
            off_pair_scores.extend([s1_o, s2_o])
            app_pair_scores.extend([s1_a, s2_a])
            off_by_at[at1[i]].append(s1_o); off_by_at[at2[i]].append(s2_o)
            app_by_at[at1[i]].append(s1_a); app_by_at[at2[i]].append(s2_a)
            uniq_off_s[q1s[i]] = s1_o; uniq_off_s[q2s[i]] = s2_o
            uniq_app_s[q1s[i]] = s1_a; uniq_app_s[q2s[i]] = s2_a
            uniq_at[q1s[i]] = at1[i]; uniq_at[q2s[i]] = at2[i]

            if both_inv[i]:
                off_inv_scores.extend([s1_o, s2_o])
                if pw1 == pw2:
                    if c1_ok or c2_ok:
                        same_one_inv += 1
                    else:
                        same_none_inv += 1
                if c1_ok and c2_ok:
                    cat_counts["both_top1_correct"] += 1
                elif pw1 == pw2:
                    if c1_ok or c2_ok:
                        cat_counts["same_pred_one_correct"] += 1
                    else:
                        cat_counts["same_pred_neither_correct"] += 1
                elif (m1[i] > tol) and (m2[i] > tol):
                    cat_counts["bidir_ok_top1_fail"] += 1
                else:
                    cat_counts["bidir_fail"] += 1

        ri = r_arr[both_inv]
        m1i, m2i = m1[both_inv], m2[both_inv]
        n_bi = int(both_inv.sum())
        uniq_scores_list = list(uniq_off_s.values())
        return {
            "n_pairs": n_p,
            "n_uniq_qids": len(uniq_off_s),
            "n_both_invocab": n_bi,
            "official_vqa_pair": float(np.mean(off_pair_scores)),
            "official_vqa_uniq": float(np.mean(uniq_scores_list)),
            "official_vqa_invocab_pair": float(np.mean(off_inv_scores)),
            "approx_vqa_pair": float(np.mean(app_pair_scores)),
            "approx_vqa_uniq": float(np.mean(list(uniq_app_s.values()))),
            "official_delta_vs_approx_pair": float(np.mean(off_pair_scores) - np.mean(app_pair_scores)),
            "off_yes_no": float(np.mean(off_by_at["yes/no"])),
            "off_number": float(np.mean(off_by_at["number"])),
            "off_other": float(np.mean(off_by_at["other"])),
            "both_modal_frac": both_top1 / n_p,
            "one_modal_frac": one_top1 / n_p,
            "neither_modal_frac": none_top1 / n_p,
            "same_pred_frac": same_p / n_p,
            "r_mean": float(np.mean(ri)),
            "r_median": float(np.median(ri)),
            "r_abs_max": float(np.max(np.abs(ri))),
            "r_pos_frac": float(np.mean(ri > tol)),
            "r_tie_frac": float(np.mean(np.abs(ri) <= tol)),
            "r_neg_frac": float(np.mean(ri < -tol)),
            "both_m_pos_frac": float(np.mean((m1i > tol) & (m2i > tol))),
            "both_top1_inv_frac": cat_counts["both_top1_correct"] / n_bi,
            "same_pred_one_inv_frac": same_one_inv / n_bi,
            "same_pred_neither_inv_frac": same_none_inv / n_bi,
            "bidir_ok_top1_fail_inv_frac": cat_counts["bidir_ok_top1_fail"] / n_bi,
            "bidir_fail_inv_frac": cat_counts["bidir_fail"] / n_bi,
            "cat_counts_inv": cat_counts,
        }

    # Historical CSV for parity check
    hist_rows = {(r["head"], int(r["seed"]), int(r["epoch"])): r for r in csv.DictReader(open(os.path.join(P, "A4_1B_RESULTS_ALL_120.csv")))}

    all_rows = []
    bg_e10_rows = []
    max_r_err_vs_hist = 0.0
    max_app_vqa_err_vs_hist = 0.0
    max_qonly_r_abs = 0.0

    # Cache for Task 4 cross-tabs (MUL ep1 & ep10, all 5 seeds)
    mul_cache = {role: {} for role in ("candidate", "probe")}

    for sd in SEEDS:
        for head in HEADS:
            for ep in CKPT_EPOCHS:
                ck_path = os.path.join(CKPT_DIR, f"{head}__s{sd}__ep{ep}.pt")
                ck = torch.load(ck_path, map_location="cpu")
                assert ck["head"] == head and ck["seed"] == sd and ck["epoch"] == ep
                for k, v in ck["state_dict"].items():
                    assert torch.isfinite(v).all(), f"nonfinite {ck_path}:{k}"
                w = prepare_weights_np(ck["state_dict"])

                row_out = {"head": head, "seed": sd, "epoch": ep}
                hr = hist_rows[(head, sd, ep)]

                for role in ("candidate", "probe"):
                    ei = eval_idx[role]
                    n_p = len(ei["pairs"])
                    pred1 = np.empty(n_p, dtype=np.int64)
                    pred2 = np.empty(n_p, dtype=np.int64)
                    m1 = np.zeros(n_p, dtype=np.float64)
                    m2 = np.zeros(n_p, dtype=np.float64)
                    r_arr = np.zeros(n_p, dtype=np.float64)
                    max1 = np.empty(n_p, dtype=np.float32)
                    max2 = np.empty(n_p, dtype=np.float32)
                    bce1 = np.zeros(n_p, dtype=np.float32)
                    bce2 = np.zeros(n_p, dtype=np.float32)

                    y1_i, y2_i, bi = ei["y1_i"], ei["y2_i"], ei["both_inv"]
                    for i in range(0, n_p, CHUNK):
                        j = min(n_p, i + CHUNK)
                        s1 = head_fwd_np(V_all[ei["vi1"][i:j]], Q_all[ei["qi1"][i:j]], w, head)
                        s2 = head_fwd_np(V_all[ei["vi2"][i:j]], Q_all[ei["qi2"][i:j]], w, head)
                        pred1[i:j] = np.argmax(s1, axis=-1)
                        pred2[i:j] = np.argmax(s2, axis=-1)
                        # Softmax max prob for confidence
                        e1 = np.exp(s1 - s1.max(axis=-1, keepdims=True)); max1[i:j] = (e1.max(axis=-1) / e1.sum(axis=-1))
                        e2 = np.exp(s2 - s2.max(axis=-1, keepdims=True)); max2[i:j] = (e2.max(axis=-1) / e2.sum(axis=-1))
                        if head == "MUL" and ep in (1, 10):
                            yt1 = np.zeros_like(s1); yt2 = np.zeros_like(s2)
                            for off_k in range(j - i):
                                for ans, cnt in ans_cnts_off[ei["q1s"][i + off_k]].items():
                                    ci = v2i_saved.get(ans)
                                    if ci is not None:
                                        yt1[off_k, ci] = soft_target_val(cnt)
                                for ans, cnt in ans_cnts_off[ei["q2s"][i + off_k]].items():
                                    ci = v2i_saved.get(ans)
                                    if ci is not None:
                                        yt2[off_k, ci] = soft_target_val(cnt)
                            bce1[i:j] = bce_sum_np(s1, yt1)
                            bce2[i:j] = bce_sum_np(s2, yt2)
                        for off_k in range(j - i):
                            idx_p = i + off_k
                            if bi[idx_p]:
                                c1, c2 = int(y1_i[idx_p]), int(y2_i[idx_p])
                                mv1 = float(s1[off_k, c1] - s1[off_k, c2])
                                mv2 = float(s2[off_k, c2] - s2[off_k, c1])
                                m1[idx_p] = mv1
                                m2[idx_p] = mv2
                                r_arr[idx_p] = mv1 + mv2

                    if head == "QONLY":
                        max_qonly_r_abs = max(max_qonly_r_abs, float(np.max(np.abs(r_arr[bi]))))
                        assert abs(float(np.mean(r_arr[bi]))) <= 1e-6, f"QONLY nonzero margin {sd}/{ep}/{role}"

                    sc = score_role_from_preds(role, pred1, pred2, m1, m2, r_arr, TIE_TOL)
                    pref = "cand" if role == "candidate" else "probe"
                    hist_r = float(hr[f"{pref}_r_mean"])
                    hist_vqa = float(hr[f"{pref}_vqa_score"])
                    max_r_err_vs_hist = max(max_r_err_vs_hist, abs(sc["r_mean"] - hist_r))
                    max_app_vqa_err_vs_hist = max(max_app_vqa_err_vs_hist, abs(sc["approx_vqa_pair"] - hist_vqa))

                    for k, v in sc.items():
                        if k != "cat_counts_inv":
                            row_out[f"{pref}_{k}"] = v

                    if head == "MUL" and ep in (1, 10):
                        mul_cache[role][(sd, ep)] = {
                            "pred1": pred1, "pred2": pred2, "m1": m1, "m2": m2, "r": r_arr,
                            "max1": max1, "max2": max2, "bce1": bce1, "bce2": bce2,
                        }

                all_rows.append(row_out)

                # Epoch-10 background evaluation (all 20 models)
                if ep == 10:
                    n_bg = len(bg_qids)
                    bg_off = np.empty(n_bg, dtype=np.float64)
                    bg_app = np.empty(n_bg, dtype=np.float64)
                    for i in range(0, n_bg, CHUNK):
                        j = min(n_bg, i + CHUNK)
                        sb = head_fwd_np(V_all[bg_vi[i:j]], Q_all[bg_qi[i:j]], w, head)
                        pb = np.argmax(sb, axis=-1)
                        for off_k in range(j - i):
                            qid = bg_qids[i + off_k]
                            pw = vocab_saved[int(pb[off_k])]
                            bg_off[i + off_k] = official_loo_score(pw, ans_list_off[qid])
                            bg_app[i + off_k] = approx_vqa_score(ans_cnts_b1[qid].get(pw, 0))
                    bg_at_arr = np.array(bg_at)
                    bg_e10_rows.append({
                        "head": head, "seed": sd, "epoch": ep,
                        "n_bg": n_bg,
                        "bg_official_vqa": float(bg_off.mean()),
                        "bg_approx_vqa": float(bg_app.mean()),
                        "bg_delta_off_minus_app": float((bg_off - bg_app).mean()),
                        "bg_off_invocab": float(bg_off[bg_inv].mean()),
                        "bg_off_yes_no": float(bg_off[bg_at_arr == "yes/no"].mean()),
                        "bg_off_number": float(bg_off[bg_at_arr == "number"].mean()),
                        "bg_off_other": float(bg_off[bg_at_arr == "other"].mean()),
                    })

        print(f"  Completed seed {sd} (24 ckpts + 4 bg ep10)", flush=True)

    # Write full 120-row corrected CSV & epoch-10 background CSV
    with open(os.path.join(P, "A4_1B_R_RESULTS_ALL_120.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
    with open(os.path.join(P, "A4_1B_R_BG_EPOCH10.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bg_e10_rows[0].keys())); w.writeheader(); w.writerows(bg_e10_rows)

    # Tie-tolerance sensitivity (epoch 10, all 4 heads, candidate & probe)
    tie_sens = {}
    for tol in TIE_GRID:
        tk = f"{tol:g}"
        tie_sens[tk] = {}
        for h in ("QONLY", "MUL"):
            rs_c, rs_p = [], []
            mp_c, mp_p = [], []
            for sd in SEEDS:
                # For QONLY recompute quickly? Better: use saved mul_cache for MUL, and r_mean=0 note for QONLY
                if h == "MUL":
                    for role, l_r, l_m in (("candidate", rs_c, mp_c), ("probe", rs_p, mp_p)):
                        bi = eval_idx[role]["both_inv"]
                        mc = mul_cache[role][(sd, 10)]
                        r_i = mc["r"][bi]; m1_i = mc["m1"][bi]; m2_i = mc["m2"][bi]
                        l_r.append(float(np.mean(np.abs(r_i) <= tol)))
                        l_m.append(float(np.mean((m1_i > tol) & (m2_i > tol))))
            if h == "MUL":
                tie_sens[tk][h] = {
                    "cand_r_tie_frac": float(np.mean(rs_c)),
                    "cand_both_m_pos_frac": float(np.mean(mp_c)),
                    "probe_r_tie_frac": float(np.mean(rs_p)),
                    "probe_both_m_pos_frac": float(np.mean(mp_p)),
                }

    # ===== TASK 4: Epoch-10 MUL Failure Decomposition, Cross-tabs & 5-Seed Overlap =====
    decomp_summary = {}
    xtab_rows = []
    overlap_summary = {}
    save_npz = {}

    for role in ("candidate", "probe"):
        ei = eval_idx[role]
        bi = ei["both_inv"]
        bi_indices = np.where(bi)[0]
        n_bi = len(bi_indices)
        seed_cats = {}

        # Per-pair static features (on both_inv)
        at_pair = []
        yfreq_min = []
        qrec_cand = []
        qrec_bg = []
        for idx_p in bi_indices:
            t1, t2 = ei["at1"][idx_p], ei["at2"][idx_p]
            at_pair.append(t1 if t1 == t2 else "mixed")
            yfreq_min.append(min(bg_freq_off[ei["y1_w"][idx_p]], bg_freq_off[ei["y2_w"][idx_p]]))
            nq = norm_q(q_by_id[ei["q1s"][idx_p]]["question"])
            qrec_cand.append(cand_q_recur[nq])
            qrec_bg.append(bg_q_recur[nq])
        yfreq_min = np.array(yfreq_min, dtype=np.int64)
        qrec_cand = np.array(qrec_cand, dtype=np.int64)
        qrec_bg = np.array(qrec_bg, dtype=np.int64)
        at_pair_arr = np.array(at_pair)

        cat_lists = collections.defaultdict(list)
        for sd in SEEDS:
            mc10 = mul_cache[role][(sd, 10)]
            mc1 = mul_cache[role][(sd, 1)]
            cats = []
            for idx_p in bi_indices:
                pw1 = vocab_saved[int(mc10["pred1"][idx_p])]
                pw2 = vocab_saved[int(mc10["pred2"][idx_p])]
                c1_ok = (pw1 == ei["y1_w"][idx_p])
                c2_ok = (pw2 == ei["y2_w"][idx_p])
                if c1_ok and c2_ok:
                    cat = "both_top1_correct"
                elif pw1 == pw2:
                    cat = "same_pred_one_correct" if (c1_ok or c2_ok) else "same_pred_neither_correct"
                elif (mc10["m1"][idx_p] > TIE_TOL) and (mc10["m2"][idx_p] > TIE_TOL):
                    cat = "bidir_ok_top1_fail"
                else:
                    cat = "bidir_fail"
                cats.append(cat)
            cats_arr = np.array(cats)
            seed_cats[sd] = cats_arr
            for c in ("both_top1_correct", "same_pred_one_correct", "same_pred_neither_correct", "bidir_ok_top1_fail", "bidir_fail"):
                cat_lists[c].append(int((cats_arr == c).sum()))

            # Save private indexed predictions for epoch 10 MUL
            save_npz[f"{role}_s{sd}_pred1"] = mc10["pred1"]
            save_npz[f"{role}_s{sd}_pred2"] = mc10["pred2"]
            save_npz[f"{role}_s{sd}_m1"] = mc10["m1"].astype(np.float32)
            save_npz[f"{role}_s{sd}_m2"] = mc10["m2"].astype(np.float32)
            save_npz[f"{role}_s{sd}_r"] = mc10["r"].astype(np.float32)
            save_npz[f"{role}_s{sd}_ep1_bce_mean"] = (0.5 * (mc1["bce1"] + mc1["bce2"])).astype(np.float32)
            save_npz[f"{role}_s{sd}_ep1_conf_mean"] = (0.5 * (mc1["max1"] + mc1["max2"])).astype(np.float32)

        save_npz[f"{role}_q1_ids"] = np.array(ei["q1s"], dtype=np.int64)
        save_npz[f"{role}_q2_ids"] = np.array(ei["q2s"], dtype=np.int64)
        save_npz[f"{role}_both_inv"] = bi

        # 5-seed mean failure category counts
        decomp_summary[role] = {
            "n_both_invocab": n_bi,
            "mean_counts": {c: float(np.mean(cat_lists[c])) for c in cat_lists},
            "mean_fracs": {c: float(np.mean(cat_lists[c]) / n_bi) for c in cat_lists},
        }

        # Seed-42 representative cross-tabs (plus 5-seed mean failure overlap)
        c42 = seed_cats[42]
        init_bce42 = 0.5 * (mul_cache[role][(42, 1)]["bce1"][bi_indices] + mul_cache[role][(42, 1)]["bce2"][bi_indices])
        init_conf42 = 0.5 * (mul_cache[role][(42, 1)]["max1"][bi_indices] + mul_cache[role][(42, 1)]["max2"][bi_indices])
        bce_q = np.quantile(init_bce42, [0.25, 0.5, 0.75])
        conf_q = np.quantile(init_conf42, [0.25, 0.5, 0.75])

        def bin_val(arr, qs_b, labels):
            return np.array([labels[int(np.searchsorted(qs_b, x))] for x in arr])

        strata = {
            "answer_type": at_pair_arr,
            "min_bg_ans_freq": bin_val(yfreq_min, [10, 100, 1000], ["<10", "10-99", "100-999", ">=1000"]),
            "cand_q_recurrence": bin_val(qrec_cand, [2, 5], ["1", "2-4", ">=5"]),
            "bg_q_recurrence": bin_val(qrec_bg, [1, 5, 20], ["0", "1-4", "5-19", ">=20"]),
            "ep1_bce_quartile": bin_val(init_bce42, bce_q, ["Q1_low", "Q2", "Q3", "Q4_high"]),
            "ep1_conf_quartile": bin_val(init_conf42, conf_q, ["Q1_low", "Q2", "Q3", "Q4_high"]),
        }
        for sname, sarr in strata.items():
            for sval in sorted(set(sarr.tolist())):
                m = (sarr == sval)
                cnt = int(m.sum())
                row_x = {"role": role, "stratum": sname, "bin": str(sval), "n_pairs": cnt}
                for c in ("both_top1_correct", "same_pred_one_correct", "same_pred_neither_correct", "bidir_ok_top1_fail", "bidir_fail"):
                    row_x[c] = int((c42[m] == c).sum())
                    row_x[f"{c}_frac"] = float((c42[m] == c).mean())
                xtab_rows.append(row_x)

        # 5-seed overlap for failure (not both_top1_correct) and each category
        ov = {}
        for cat_lbl in ("any_failure", "same_pred_one_correct", "same_pred_neither_correct", "bidir_ok_top1_fail", "bidir_fail"):
            masks = [(seed_cats[sd] != "both_top1_correct") if cat_lbl == "any_failure" else (seed_cats[sd] == cat_lbl) for sd in SEEDS]
            cnt_seeds = np.sum(np.stack(masks, axis=0), axis=0)
            jacc = []
            for a_i in range(len(SEEDS)):
                for b_i in range(a_i + 1, len(SEEDS)):
                    u = int((masks[a_i] | masks[b_i]).sum())
                    inter = int((masks[a_i] & masks[b_i]).sum())
                    jacc.append(inter / u if u > 0 else 1.0)
            ov[cat_lbl] = {
                "all_5_seeds": int((cnt_seeds == 5).sum()),
                "ge_3_seeds": int((cnt_seeds >= 3).sum()),
                "any_seed": int((cnt_seeds >= 1).sum()),
                "mean_pairwise_jaccard": float(np.mean(jacc)),
            }
        overlap_summary[role] = ov

    with open(os.path.join(P, "A4_1B_R_FAILURE_XTABS_MUL_EP10.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(xtab_rows[0].keys())); w.writeheader(); w.writerows(xtab_rows)
    np.savez_compressed(os.path.join(OUT_PRIV, "ep10_mul_preds_private.npz"), **save_npz)

    # Epoch-10 summary & MUL - others contrasts
    e10 = {}
    for h in HEADS:
        sr = [r for r in all_rows if r["head"] == h and r["epoch"] == 10]
        sb = [r for r in bg_e10_rows if r["head"] == h]
        e10[h] = {
            k: float(np.mean([r[k] for r in sr]))
            for k in (
                "cand_official_vqa_pair", "cand_official_vqa_uniq", "cand_official_vqa_invocab_pair",
                "cand_approx_vqa_pair", "cand_official_delta_vs_approx_pair",
                "cand_off_yes_no", "cand_off_number", "cand_off_other",
                "cand_both_modal_frac", "cand_one_modal_frac", "cand_neither_modal_frac", "cand_same_pred_frac",
                "cand_r_mean", "cand_r_pos_frac", "cand_r_tie_frac", "cand_r_neg_frac", "cand_both_m_pos_frac",
                "probe_official_vqa_pair", "probe_official_vqa_uniq", "probe_official_vqa_invocab_pair",
                "probe_approx_vqa_pair", "probe_official_delta_vs_approx_pair",
                "probe_off_yes_no", "probe_off_number", "probe_off_other",
                "probe_both_modal_frac", "probe_r_mean", "probe_both_m_pos_frac",
            )
        }
        e10[h]["bg_official_vqa"] = float(np.mean([r["bg_official_vqa"] for r in sb]))
        e10[h]["bg_approx_vqa"] = float(np.mean([r["bg_approx_vqa"] for r in sb]))
        e10[h]["bg_delta_off_minus_app"] = float(np.mean([r["bg_delta_off_minus_app"] for r in sb]))
    contrasts = {
        f"MUL_minus_{h}": {
            k: e10["MUL"][k] - e10[h][k]
            for k in ("cand_official_vqa_pair", "cand_approx_vqa_pair", "cand_r_mean", "probe_official_vqa_pair", "probe_r_mean", "bg_official_vqa")
        }
        for h in ("QONLY", "IONLY", "ADD")
    }

    rcpt = {
        "schema_version": "paper_a_a4_1b_r_audit_receipt_v1",
        "status": "A4_1B_R_AUDIT_COMPLETE_WITH_TRAINING_DIFF" if training_diff_detected else "A4_1B_R_AUDIT_COMPLETE",
        "date": "2026-12-31",
        "generated_by": "acmmm/paper_a/a4_1b_r_audit.py",
        "script_sha256": sha256_file(__file__),
        "cpu_only": True,
        "elapsed_s": round(time.time() - t0, 2),
        "development_role_status": "UNOPENED_SEALED",
        "zero_a4_production_imports": True,
        "task1_norm_diag": {
            "n_unique_raw_diff_strings": len(raw_diffs),
            "n_ans_instances_checked": n_ans_instances_checked,
            "n_ans_instances_diff": n_ans_instances_diff,
            "modal_diff_qids_count": len(modal_diff_qids),
            "bg_modal_diff_qids_count": len(bg_modal_diff_qids),
            "vocab_order_diffs_count": len(vocab_order_diffs),
            "soft_target_diff_qids_count": len(soft_target_diff_qids),
            "cond_vs_uncond_raw_diff_qids_count": len(cond_vs_uncond_raw_diff_qids),
            "elig_diff": elig_diff,
            "training_diff_detected": training_diff_detected,
        },
        "loo_10_subset_parity": loo_check,
        "n_checkpoints_reconstructed_numpy": len(all_rows),
        "n_bg_ep10_models": len(bg_e10_rows),
        "max_r_err_vs_hist_csv": max_r_err_vs_hist,
        "max_approx_vqa_err_vs_hist_csv": max_app_vqa_err_vs_hist,
        "max_qonly_r_abs": max_qonly_r_abs,
        "epoch10_summary": e10,
        "epoch10_contrasts": contrasts,
        "tie_tol_sensitivity_mul_ep10": tie_sens,
        "failure_decomp_mul_ep10": decomp_summary,
        "five_seed_overlap_mul_ep10": overlap_summary,
    }
    json.dump(rcpt, open(os.path.join(R, "A4_1B_R_AUDIT_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(
        f"DONE A4-1B-R AUDIT: ckpts={len(all_rows)}, bg={len(bg_e10_rows)}, "
        f"r_err={max_r_err_vs_hist:.2e}, app_vqa_err={max_app_vqa_err_vs_hist:.2e}, "
        f"qonly_max={max_qonly_r_abs:.2e}, training_diff={training_diff_detected}, elapsed={rcpt['elapsed_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
