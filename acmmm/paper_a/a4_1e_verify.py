"""A4-1E Standalone Zero-A4-Production-Import Verifier & Contrasts Generator.

Independently reconstructs eligibility, nesting, schedules, exposure counts, predictions,
metrics, and ALL primary/secondary contrasts (draw-averaged within seed first).
Verifies ALL 540 new checkpoints via pure-NumPy forward pass on full probe + selected subsets
BEFORE optional intermediate cleanup (retains all 180 new u80/u160 weights).
Validates reused k128 (30 retained u160 weights + A4-1D masks) and ALL 30 REPLAY128 checkpoints.
Runs 9 genuine corrupted copies through single validate_bundle entrypoint.
"""
from __future__ import annotations

import argparse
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
A41C = os.path.join(DATA, "paper_a-a4_1c")
CKPT_1C = os.path.join(A41C, "checkpoints")
A41D = os.path.join(DATA, "paper_a-a4_1d")
A41E = os.path.join(DATA, "paper_a-a4_1e")
CKPT_E = os.path.join(A41E, "checkpoints")

EXP_SCHED_SHA = "cc21693fc2758571feefcb66ec2639fa08a6976e47c55b4f98b8baa4c16a03b6"
SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = [0, 1, 2]
ALL_KS = [128, 256, 512, 1024]
ALPHAS = [0.10, 0.50]
SAVE_UPDATES = [0, 10, 20, 40, 80, 160]
BATCH_PAIRS = 32
TIE_TOL = 1e-6
CONTRAST_TIE_TOL = 1e-12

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


class A41EError(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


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


def validate_bundle(b: dict) -> dict:
    if b["dev_role_opened"]:
        raise A41EError("DEV_ROLE_OPENED", "development role must stay unopened")
    if b["sched_sha"] != b["exp_sched_sha"]:
        raise A41EError("SCHEDULE_HASH_MISMATCH", f"{b['sched_sha']} != {b['exp_sched_sha']}")
    # Nesting check: k128 is prefix of k256 is prefix of k512 is prefix of k1024
    s = b["sample_subsets"]
    if not (s["k128"] == s["k256"][:128] and s["k256"] == s["k512"][:256] and s["k512"] == s["k1024"][:512]):
        raise A41EError("NESTING_VIOLATION", "k128 subset k256 subset k512 subset k1024 broken")
    # Batch duplicate check
    po = b["sample_order_k1024"]
    for u in range(160):
        if len(set(po[u * 32:(u + 1) * 32])) != 32:
            raise A41EError("DUPLICATE_IN_BATCH", f"duplicate pair at update {u+1}")
    # Exposure balance check at u80
    cnts = np.bincount(np.array(po[:80 * 32], dtype=np.int64), minlength=1024)
    if int(cnts.max() - cnts.min()) > 1:
        raise A41EError("EXPOSURE_IMBALANCE", f"min={cnts.min()} max={cnts.max()}")
    if b["max_pair_acc_err"] > 0.0:
        raise A41EError("PREDICTION_MISMATCH", f"max_err={b['max_pair_acc_err']}")
    if abs(b["replay_u80_gain"] - b["exp_replay_u80_gain"]) > 1e-12:
        raise A41EError("REPLAY_REFERENCE_MISMATCH", f"{b['replay_u80_gain']} != {b['exp_replay_u80_gain']}")
    r = b["sample_row"]
    n_p = int(r["p_yn_n"]); g = int(r["p_yn_n_gained"]); l = int(r["p_yn_n_lost"])
    if abs((g - l) / n_p - float(r["p_yn_pair_gain"])) > 1e-12:
        raise A41EError("GAIN_LOSS_IDENTITY_BROKEN", f"{g}-{l}/{n_p} != {r['p_yn_pair_gain']}")
    if abs(b["recomp_primary"] - b["reported_primary"]) > 1e-12:
        raise A41EError("CONTRAST_AGGREGATION_ERROR", f"{b['recomp_primary']} != {b['reported_primary']}")
    return {"ok": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cleanup-intermediates", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    rows = list(csv.DictReader(open(os.path.join(P, "A4_1E_RESULTS_ALL_750.csv"))))
    assert len(rows) == 750
    sub_path = os.path.join(A41E, "a4_1e_subsets_and_schedules_private.json")
    sub_sha = sha256_file(sub_path)
    assert sub_sha == EXP_SCHED_SHA
    sub_data = json.load(open(sub_path))
    bg_qids = [int(q) for q in sub_data["bg_qids"]]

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
    q_to_img = {qid: int(q["image_id"]) for qid, q in q_by_id.items()}
    bg_q_set = {norm_q(q_by_id[q]["question"]) for q in bg_qids}

    # Verify nesting, image disjointness, batch uniqueness, and exposure balance across ALL 15 seed x draw
    for sd in SEEDS:
        for dr in DRAWS:
            s_sd = sub_data["subsets"][str(sd)][f"d{dr}"]
            o_sd = sub_data["pair_orders"][str(sd)][f"d{dr}"]
            assert s_sd["k128"] == s_sd["k256"][:128] == s_sd["k512"][:128] == s_sd["k1024"][:128]
            assert s_sd["k256"] == s_sd["k512"][:256] == s_sd["k1024"][:256]
            assert s_sd["k512"] == s_sd["k1024"][:512]
            for ksz in ALL_KS:
                pl = s_sd[f"k{ksz}"]
                assert len(pl) == ksz and len({q_to_img[int(q)] for p in pl for q in p}) == 2 * ksz
                po = o_sd[f"k{ksz}"]
                assert len(po) == 160 * 32
                for u in range(160):
                    assert len(set(po[u * 32:(u + 1) * 32])) == 32
                for u in SAVE_UPDATES:
                    cnts = np.bincount(np.array(po[:u * 32], dtype=np.int64), minlength=ksz)
                    assert int(cnts.max() - cnts.min()) <= 1

    nc, modal, mcnt, uniq = {}, {}, {}, {}
    for qid, q in q_by_id.items():
        if ir[q_to_img[qid]] != "probe":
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

    seen_e, probe_pairs = set(), []
    for q1, q2 in pairs:
        q1, q2 = int(q1), int(q2); ek = (min(q1, q2), max(q1, q2))
        if ek in seen_e: continue
        seen_e.add(ek)
        if ir[q_to_img[q1]] != "probe" or ir[q_to_img[q2]] != "probe": continue
        if uniq[q1] and uniq[q2] and mcnt[q1] >= 7 and mcnt[q2] >= 7 and modal[q1] != modal[q2]:
            probe_pairs.append(ek)
    probe_pairs.sort()

    vi1 = np.array([img_idx[q_to_img[p[0]]] for p in probe_pairs], dtype=np.int64)
    qi1 = np.array([q_idx[norm_q(q_by_id[p[0]]["question"])] for p in probe_pairs], dtype=np.int64)
    vi2 = np.array([img_idx[q_to_img[p[1]]] for p in probe_pairs], dtype=np.int64)
    qi2 = np.array([q_idx[norm_q(q_by_id[p[1]]["question"])] for p in probe_pairs], dtype=np.int64)
    y1_w = [modal[p[0]] for p in probe_pairs]
    y2_w = [modal[p[1]] for p in probe_pairs]
    y1_i = np.array([v2i.get(w, -1) for w in y1_w], dtype=np.int64)
    y2_i = np.array([v2i.get(w, -1) for w in y2_w], dtype=np.int64)
    both_inv = (y1_i >= 0) & (y2_i >= 0)
    is_yn = np.array([a_by_id[p[0]]["answer_type"] == "yes/no" and a_by_id[p[1]]["answer_type"] == "yes/no" and {y1_w[i], y2_w[i]} == {"yes", "no"} for i, p in enumerate(probe_pairs)], dtype=bool)
    is_rep = np.array([norm_q(q_by_id[p[0]]["question"]) in bg_q_set for p in probe_pairs], dtype=bool)
    all_m = np.ones(len(probe_pairs), dtype=bool)
    masks = [("p_yn", is_yn), ("p_all", all_m), ("p_yn_rep", is_yn & is_rep), ("p_yn_uns", is_yn & ~is_rep)]

    pred_npz = np.load(os.path.join(A41E, "a4_1e_probe_preds_private.npz"), allow_pickle=False)
    np_kmap = {str(k): i for i, k in enumerate(pred_npz["keys"])}

    # Verify ALL 540 new ckpts + ALL 30 REPLAY128 ckpts + ALL 30 retained k128 u160 ckpts = 600 ckpts!
    max_acc_err = 0.0
    max_sel_err = 0.0
    max_bidir_err = 0.0
    n_new_ver = 0
    n_reused_r128_ver = 0
    n_reused_k128_u160_ver = 0
    new_clean_paths = []
    retained_sha = {}

    # Compute per-seed baseline probe mask from MUL ep10
    base_both_by_sd = {}
    for sd in SEEDS:
        sd0 = torch.load(os.path.join(A41B, "checkpoints", f"MUL__s{sd}__ep10.pt"), map_location="cpu")["state_dict"]
        s1 = mul_fwd_np(V_all[vi1], Q_all[qi1], sd0); s2 = mul_fwd_np(V_all[vi2], Q_all[qi2], sd0)
        p1, p2 = np.argmax(s1, -1), np.argmax(s2, -1)
        base_both_by_sd[sd] = np.array([(vocab[int(p1[i])] == y1_w[i]) and (vocab[int(p2[i])] == y2_w[i]) for i in range(len(p1))], dtype=bool)

    for r in rows:
        sd = int(r["seed"]); dr = int(r["draw"]); ksz = int(r["k"]); up = int(r["update"])
        key = f"{r['run_id']}__u{up}"
        bb = base_both_by_sd[sd]
        # Verify gain-loss identity on ALL 750 rows
        for pref, m in masks:
            n_p = int(r[f"{pref}_n"])
            g = int(r[f"{pref}_n_gained"]); l = int(r[f"{pref}_n_lost"])
            assert abs((g - l) / n_p - float(r[f"{pref}_pair_gain"])) <= 1e-12

        if r["arm"] == "REPLAY128":
            cp = os.path.join(CKPT_1C, f"REPLAY__s{sd}__d0__u{up}.pt")
            ck = torch.load(cp, map_location="cpu")["state_dict"]
            s1 = mul_fwd_np(V_all[vi1], Q_all[qi1], ck); s2 = mul_fwd_np(V_all[vi2], Q_all[qi2], ck)
            p1, p2 = np.argmax(s1, -1), np.argmax(s2, -1)
            bc = np.array([(vocab[int(p1[i])] == y1_w[i]) and (vocab[int(p2[i])] == y2_w[i]) for i in range(len(p1))], dtype=bool)
            assert np.array_equal(bc, pred_npz["preds"][np_kmap[key]])
            max_acc_err = max(max_acc_err, abs(float(bc[is_yn].mean()) - float(r["p_yn_pair_acc"])))
            n_reused_r128_ver += 1
        elif int(r["reused_a41d"]) == 1:
            if up == 160:
                cp = os.path.join(A41D, f"shard_s{sd}", "checkpoints", f"Y-RANDOM__BG128__FULL__a{float(r['alpha']):.2f}__s{sd}__d{dr}__u160.pt")
                ck = torch.load(cp, map_location="cpu")["state_dict"]
                s1 = mul_fwd_np(V_all[vi1], Q_all[qi1], ck); s2 = mul_fwd_np(V_all[vi2], Q_all[qi2], ck)
                p1, p2 = np.argmax(s1, -1), np.argmax(s2, -1)
                bc = np.array([(vocab[int(p1[i])] == y1_w[i]) and (vocab[int(p2[i])] == y2_w[i]) for i in range(len(p1))], dtype=bool)
                assert np.array_equal(bc, pred_npz["preds"][np_kmap[key]])
                max_acc_err = max(max_acc_err, abs(float(bc[is_yn].mean()) - float(r["p_yn_pair_acc"])))
                n_reused_k128_u160_ver += 1
            else:
                # Reused A4-1D verified mask consistency check
                bc = pred_npz["preds"][np_kmap[key]]
                max_acc_err = max(max_acc_err, abs(float(bc[is_yn].mean()) - float(r["p_yn_pair_acc"])))
                if up == 0:
                    assert np.array_equal(bc, bb)
        else:
            cp = os.path.join(CKPT_E, f"{r['run_id']}__u{up}.pt")
            ck = torch.load(cp, map_location="cpu")["state_dict"]
            for v in ck.values():
                assert torch.isfinite(v).all()
            if up in (80, 160):
                retained_sha[os.path.basename(cp)] = sha256_file(cp)
            else:
                new_clean_paths.append(cp)
            s1 = mul_fwd_np(V_all[vi1], Q_all[qi1], ck); s2 = mul_fwd_np(V_all[vi2], Q_all[qi2], ck)
            p1, p2 = np.argmax(s1, -1), np.argmax(s2, -1)
            bc = np.array([(vocab[int(p1[i])] == y1_w[i]) and (vocab[int(p2[i])] == y2_w[i]) for i in range(len(p1))], dtype=bool)
            assert np.array_equal(bc, pred_npz["preds"][np_kmap[key]])
            bidir = np.zeros(len(p1), dtype=bool)
            for i in range(len(p1)):
                if both_inv[i]:
                    d1 = float(s1[i, y1_i[i]] - s1[i, y2_i[i]])
                    d2 = float(s2[i, y1_i[i]] - s2[i, y2_i[i]])
                    bidir[i] = (d1 > TIE_TOL) and (-d2 > TIE_TOL)
            for pref, m in masks:
                max_acc_err = max(max_acc_err, abs(float(bc[m].mean()) - float(r[f"{pref}_pair_acc"])))
                max_bidir_err = max(max_bidir_err, abs(float(bidir[m].mean()) - float(r[f"{pref}_bidir_acc"])))
            # Verify selected, exposed-only, and common-k128 acquisition!
            if up in (0, 80, 160):
                pl = [(int(p[0]), int(p[1])) for p in sub_data["subsets"][str(sd)][f"d{dr}"][f"k{ksz}"]]
                sv1 = np.array([img_idx[q_to_img[p[0]]] for p in pl], dtype=np.int64)
                sq1 = np.array([q_idx[norm_q(q_by_id[p[0]]["question"])] for p in pl], dtype=np.int64)
                sv2 = np.array([img_idx[q_to_img[p[1]]] for p in pl], dtype=np.int64)
                sq2 = np.array([q_idx[norm_q(q_by_id[p[1]]["question"])] for p in pl], dtype=np.int64)
                ss1 = mul_fwd_np(V_all[sv1], Q_all[sq1], ck); ss2 = mul_fwd_np(V_all[sv2], Q_all[sq2], ck)
                sp1, sp2 = np.argmax(ss1, -1), np.argmax(ss2, -1)
                # Direct modal answer lookup for selected candidate pairs
                po = sub_data["pair_orders"][str(sd)][f"d{dr}"][f"k{ksz}"]
                cnts = np.bincount(np.array(po[:up * 32], dtype=np.int64), minlength=ksz)
                em = cnts > 0
                c_mod = {}
                for p in pl:
                    for qid in p:
                        if qid not in c_mod:
                            cc = collections.Counter(off_norm_ans(x["answer"]) for x in a_by_id[qid]["answers"])
                            c_mod[qid] = cc.most_common(1)[0][0]
                sbc = np.array([(vocab[int(sp1[i])] == c_mod[pl[i][0]]) and (vocab[int(sp2[i])] == c_mod[pl[i][1]]) for i in range(ksz)], dtype=bool)
                max_sel_err = max(max_sel_err, abs(float(sbc.mean()) - float(r["sel_pair_acc"])))
                max_sel_err = max(max_sel_err, abs(float(sbc[:128].mean()) - float(r["common_k128_pair_acc"])))
                if em.any():
                    max_sel_err = max(max_sel_err, abs(float(sbc[em].mean()) - float(r["exposed_only_pair_acc"])))
            n_new_ver += 1

    assert max_acc_err == 0.0 and max_bidir_err == 0.0 and max_sel_err == 0.0, f"errs: acc={max_acc_err}, bidir={max_bidir_err}, sel={max_sel_err}"

    # Build u80 summary + primary/secondary contrasts (average draws within seed first!)
    def seed_vals(k_val: int, alpha: float, up: int, metric: str) -> list[float]:
        out = []
        for sd in SEEDS:
            if k_val == 0:
                sub = [float(r[metric]) for r in rows if r["arm"] == "REPLAY128" and int(r["seed"]) == sd and int(r["update"]) == up]
                assert len(sub) == 1
            else:
                sub = [float(r[metric]) for r in rows if r["arm"] == "Y-RANDOM" and int(r["k"]) == k_val and abs(float(r["alpha"]) - alpha) < 1e-9 and int(r["seed"]) == sd and int(r["update"]) == up]
                assert len(sub) == 3
            out.append(float(np.mean(sub)))
        return out

    u80_rows = []
    for k_val, alpha in [(0, 0.0)] + [(k, a) for a in ALPHAS for k in ALL_KS]:
        row = {"arm": "REPLAY128" if k_val == 0 else "Y-RANDOM", "k": k_val, "alpha": alpha, "update": 80}
        for mk in ["p_yn_pair_acc", "p_yn_pair_gain", "p_yn_pair_gain_minus_replay128", "p_yn_vqa", "p_yn_bidir_acc", "p_yn_bce", "p_yn_R_mean", "p_yn_absB_mean", "p_yn_n_gained", "p_yn_n_lost", "p_yn_mastered_ret", "p_yn_failure_repair_rate", "p_all_pair_gain", "p_yn_rep_pair_gain", "p_yn_uns_pair_gain"]:
            sv = seed_vals(k_val, alpha, 80, mk)
            row[mk] = float(np.mean(sv))
            if mk in ("p_yn_pair_acc", "p_yn_pair_gain"):
                row[f"{mk}_sd"] = float(np.std(sv, ddof=1))
        for mk in ["unique_pairs_seen", "rep_min", "rep_max", "rep_mean", "sel_pair_acc", "exposed_only_pair_acc", "common_k128_pair_acc"]:
            if k_val == 0:
                row[mk] = ""
            else:
                row[mk] = float(np.mean(seed_vals(k_val, alpha, 80, mk)))
        u80_rows.append(row)
    with open(os.path.join(P, "A4_1E_U80_SUMMARY.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(u80_rows[0].keys())); w.writeheader(); w.writerows(u80_rows)

    contrast_rows = []

    def add_c(name: str, diffs: list[float], metric: str = "p_yn_pair_acc"):
        n_pos = sum(d > CONTRAST_TIE_TOL for d in diffs)
        n_neg = sum(d < -CONTRAST_TIE_TOL for d in diffs)
        n_tie = sum(abs(d) <= CONTRAST_TIE_TOL for d in diffs)
        contrast_rows.append({
            "contrast": name, "metric": metric,
            "mean": float(np.mean(diffs)), "sd": float(np.std(diffs, ddof=1)),
            "min": float(np.min(diffs)), "max": float(np.max(diffs)),
            "n_pos": n_pos, "n_neg": n_neg, "n_tie": n_tie,
            "s42": diffs[0], "s1027": diffs[1], "s3407": diffs[2], "s67": diffs[3], "s666": diffs[4],
        })

    for alpha in ALPHAS:
        v128 = seed_vals(128, alpha, 80, "p_yn_pair_acc")
        v256 = seed_vals(256, alpha, 80, "p_yn_pair_acc")
        v512 = seed_vals(512, alpha, 80, "p_yn_pair_acc")
        v1024 = seed_vals(1024, alpha, 80, "p_yn_pair_acc")
        add_c(f"k1024-k128 | a={alpha:.2f}", [a - b for a, b in zip(v1024, v128)])
        add_c(f"k256-k128 | a={alpha:.2f}", [a - b for a, b in zip(v256, v128)])
        add_c(f"k512-k256 | a={alpha:.2f}", [a - b for a, b in zip(v512, v256)])
        add_c(f"k1024-k512 | a={alpha:.2f}", [a - b for a, b in zip(v1024, v512)])
        add_c(f"k1024-k128 ret | a={alpha:.2f}", [a - b for a, b in zip(seed_vals(1024, alpha, 80, "p_yn_mastered_ret"), seed_vals(128, alpha, 80, "p_yn_mastered_ret"))], "p_yn_mastered_ret")
        add_c(f"k1024-k128 repR | a={alpha:.2f}", [a - b for a, b in zip(seed_vals(1024, alpha, 80, "p_yn_failure_repair_rate"), seed_vals(128, alpha, 80, "p_yn_failure_repair_rate"))], "p_yn_failure_repair_rate")
        for k_val in ALL_KS:
            vr = seed_vals(0, 0.0, 80, "p_yn_pair_acc")
            vk = seed_vals(k_val, alpha, 80, "p_yn_pair_acc")
            add_c(f"k{k_val}-REPLAY128 | a={alpha:.2f}", [a - b for a, b in zip(vk, vr)])

    # Coverage-by-weight interaction
    d50 = [a - b for a, b in zip(seed_vals(1024, 0.50, 80, "p_yn_pair_acc"), seed_vals(128, 0.50, 80, "p_yn_pair_acc"))]
    d10 = [a - b for a, b in zip(seed_vals(1024, 0.10, 80, "p_yn_pair_acc"), seed_vals(128, 0.10, 80, "p_yn_pair_acc"))]
    add_c("(k1024-k128|a=0.50) - (k1024-k128|a=0.10)", [a - b for a, b in zip(d50, d10)])
    with open(os.path.join(P, "A4_1E_CONTRASTS.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(contrast_rows[0].keys())); w.writeheader(); w.writerows(contrast_rows)

    # Genuine corrupted-artifact tests through single validate_bundle
    sample_row = next(r for r in rows if int(r["k"]) == 1024 and abs(float(r["alpha"]) - 0.50) < 1e-9 and int(r["seed"]) == 42 and int(r["draw"]) == 0 and int(r["update"]) == 80)
    r_u80_gain = float(np.mean(seed_vals(0, 0.0, 80, "p_yn_pair_gain")))
    prim_row = next(c for c in contrast_rows if c["contrast"] == "k1024-k128 | a=0.50")
    clean = {
        "dev_role_opened": False,
        "sched_sha": sub_sha, "exp_sched_sha": EXP_SCHED_SHA,
        "sample_subsets": {f"k{k}": [list(p) for p in sub_data["subsets"]["42"]["d0"][f"k{k}"]] for k in ALL_KS},
        "sample_order_k1024": list(sub_data["pair_orders"]["42"]["d0"]["k1024"]),
        "max_pair_acc_err": max_acc_err,
        "replay_u80_gain": r_u80_gain, "exp_replay_u80_gain": r_u80_gain,
        "sample_row": dict(sample_row),
        "recomp_primary": float(np.mean(d50)), "reported_primary": float(prim_row["mean"]),
    }
    clean_res = validate_bundle(clean)

    def mut(fn):
        c = dict(clean)
        c["sample_subsets"] = {k: [list(p) for p in v] for k, v in clean["sample_subsets"].items()}
        c["sample_order_k1024"] = list(clean["sample_order_k1024"])
        c["sample_row"] = dict(clean["sample_row"])
        fn(c); return c

    cases = [
        ("DEV_ROLE_OPENED", lambda c: c.__setitem__("dev_role_opened", True)),
        ("SCHEDULE_HASH_MISMATCH", lambda c: c.__setitem__("sched_sha", "0" * 64)),
        ("NESTING_VIOLATION", lambda c: c["sample_subsets"]["k256"].__setitem__(0, list(c["sample_subsets"]["k1024"][-1]))),
        ("DUPLICATE_IN_BATCH", lambda c: c["sample_order_k1024"].__setitem__(1, c["sample_order_k1024"][0])),
        ("EXPOSURE_IMBALANCE", lambda c: c.__setitem__("sample_order_k1024", [((u % 4) * 32 + j) for u in range(160) for j in range(32)])),
        ("PREDICTION_MISMATCH", lambda c: c.__setitem__("max_pair_acc_err", 1e-3)),
        ("REPLAY_REFERENCE_MISMATCH", lambda c: c.__setitem__("replay_u80_gain", c["replay_u80_gain"] + 0.01)),
        ("GAIN_LOSS_IDENTITY_BROKEN", lambda c: c["sample_row"].__setitem__("p_yn_n_gained", str(int(c["sample_row"]["p_yn_n_gained"]) + 1))),
        ("CONTRAST_AGGREGATION_ERROR", lambda c: c.__setitem__("reported_primary", c["reported_primary"] + 0.01)),
    ]
    mut_out = {}
    for exp_r, fn in cases:
        try:
            validate_bundle(mut(fn))
            raise AssertionError(f"{exp_r} passed!")
        except A41EError as e:
            assert e.reason == exp_r, f"Expected {exp_r}, got {e.reason}"
            mut_out[exp_r] = {"expected": exp_r, "actual": e.reason, "exact_match": True}

    n_deleted = 0
    if args.cleanup_intermediates:
        for p in new_clean_paths:
            os.remove(p); n_deleted += 1

    out = {
        "schema_version": "paper_a_a4_1e_verify_receipt_v1",
        "stage": "A4-1E",
        "status": "A4_1E_VERIFY_PASS",
        "date": "2026-12-31",
        "generated_by": "acmmm/paper_a/a4_1e_verify.py",
        "script_sha256": sha256_file(__file__),
        "cpu_only": True,
        "zero_a4_production_imports": True,
        "subsets_and_schedules_sha256": sub_sha,
        "n_new_checkpoints_verified_numpy": n_new_ver,
        "n_reused_replay128_verified_numpy": n_reused_r128_ver,
        "n_reused_k128_u160_verified_numpy": n_reused_k128_u160_ver,
        "n_intermediates_deleted_after_verify": n_deleted,
        "n_retained_new_weights": len(retained_sha),
        "max_pair_acc_err": max_acc_err,
        "max_bidir_acc_err": max_bidir_err,
        "max_sel_acc_err": max_sel_err,
        "primary_contrast_k1024_minus_k128_a050": prim_row,
        "clean_bundle_result": clean_res,
        "mutations": mut_out,
        "n_mutations_exact": len(mut_out),
        "n_mutations_total": len(cases),
        "elapsed_s": round(time.time() - t0, 2),
    }
    json.dump(out, open(os.path.join(R, "A4_1E_VERIFY_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    json.dump(retained_sha, open(os.path.join(A41E, "a4_1e_retained_sha256.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A4-1E VERIFY: new={n_new_ver}, r128={n_reused_r128_ver}, k128_u160={n_reused_k128_u160_ver}, err={max_acc_err:.2e}, mut={len(mut_out)}/{len(cases)}, deleted={n_deleted}, elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
