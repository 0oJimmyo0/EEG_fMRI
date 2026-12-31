"""A4-1D Standalone Zero-A4-Production-Import Per-Seed Shard Verifier.

Independently reconstructs via pure-NumPy forward pass (zero A4 imports, zero PyTorch forward):
- ALL 546 new checkpoints + ALL 66 reused A4-1C checkpoints = 612 checkpoints in seed shard.
- ALL probe metrics (yes/no, all, repeated, unseen, number, other), gain-loss identities,
  and exclusive/overlap identities against same-step REPLAY128.
- Exact objective values (FULL BCE, ENDPOINT softplus, RELATION softplus) at u0 in pure NumPy.
- Exact subset sizes, image disjointness, SMD<=0.10, and schedule hash.

If --cleanup-intermediates is passed, deletes u0/u10/u20/u40/u80 new checkpoints ONLY after
all 612 checkpoints pass verification with exact agreement (keeping all 91 final u160 weights
plus REPLAY64 u80 and compact prediction masks/receipts).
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

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
A40_RAW = os.path.join(DATA, "paper_a-a4_0", "raw_meta")
A41A_MAN = os.path.join(DATA, "paper_a-a4_1a", "a4_1a_manifests_seed42_private.json")
A41B = os.path.join(DATA, "paper_a-a4_1b")
A41C = os.path.join(DATA, "paper_a-a4_1c")
CKPT_1C = os.path.join(A41C, "checkpoints")
A41D = os.path.join(DATA, "paper_a-a4_1d")
EXP_SUB_SHA = "8c1b3d2a03c69cee881577a6f6fa43a6efec89496d6a36949cc90188d04ce5d8"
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


def soft_target_val(c: int) -> float:
    return min(1.0, c * 0.3) if c < 4 else 1.0


def softplus_np(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def bce_logits_sum_np(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    # Exact stable BCE with logits summed over vocab
    return (np.maximum(logits, 0.0) - logits * targets + np.log1p(np.exp(-np.abs(logits)))).sum(axis=-1)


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cleanup-intermediates", action="store_true")
    args = ap.parse_args()
    sd = args.seed
    t0 = time.time()

    shard_dir = os.path.join(A41D, f"shard_s{sd}")
    ckpt_dir = os.path.join(shard_dir, "checkpoints")
    rows = list(csv.DictReader(open(os.path.join(shard_dir, f"shard_s{sd}_results.csv"))))
    diag_rows = list(csv.DictReader(open(os.path.join(shard_dir, f"shard_s{sd}_diagnostics.csv"))))
    assert len(rows) == 612, f"Expected 612 rows, got {len(rows)}"

    sub_path = os.path.join(A41C, "a4_1c_subsets_and_schedules_private.json")
    sub_sha = sha256_file(sub_path)
    assert sub_sha == EXP_SUB_SHA, f"Schedule SHA mismatch: {sub_sha}"
    sub_data = json.load(open(sub_path))
    bg_qids = [int(q) for q in sub_data["bg_qids"]]

    ir = {int(k): v for k, v in json.load(open(A41A_MAN))["B40"].items()}
    vocab = json.load(open(os.path.join(A41B, "b40_s42_bg_vocab3000_private.json")))
    v2i = {w: i for i, w in enumerate(vocab)}
    n_cls = len(vocab)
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

    # Verify subset image disjointness and matching balance for this seed
    for dr in (0, 1, 2):
        assert sub_data["subsets"][str(sd)][f"d{dr}"]["ok_match"] is True
        smds = sub_data["subsets"][str(sd)][f"d{dr}"]["smd_match"]
        max_s = max(abs(float(v)) for v in smds.values()) if isinstance(smds, dict) else max(abs(float(v)) for v in smds)
        assert max_s <= 0.10
        for arm in ("Y-LOSS", "Y-RANDOM", "Y-MATCH-O", "Y-MATCH-R"):
            pl = sub_data["subsets"][str(sd)][f"d{dr}"][arm]
            assert len(pl) == 128
            assert len({q_to_img[int(q)] for p in pl for q in p}) == 256

    nc, ans_cnts, modal, mcnt, uniq = {}, {}, {}, {}, {}
    for qid, q in q_by_id.items():
        if ir[q_to_img[qid]] not in ("background", "candidate", "probe"):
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
    is_num = np.array([a_by_id[p[0]]["answer_type"] == "number" and a_by_id[p[1]]["answer_type"] == "number" for p in probe_pairs], dtype=bool)
    is_oth = (~is_yn) & (~is_num)
    is_rep = np.array([norm_q(q_by_id[p[0]]["question"]) in bg_q_set for p in probe_pairs], dtype=bool)
    all_m = np.ones(len(probe_pairs), dtype=bool)
    masks = [("p_yn", is_yn), ("p_all", all_m), ("p_yn_rep", is_yn & is_rep), ("p_yn_uns", is_yn & ~is_rep), ("p_num", is_num), ("p_oth", is_oth)]

    # Verify exact pure-NumPy objective values at u0 for FULL / ENDPOINT / RELATION on Y-MATCH-O d0
    init_sd = torch.load(os.path.join(A41B, "checkpoints", f"MUL__s{sd}__ep10.pt"), map_location="cpu")["state_dict"]
    mo_pl = [(int(p[0]), int(p[1])) for p in sub_data["subsets"][str(sd)]["d0"]["Y-MATCH-O"]]
    po_d0 = sub_data["pair_orders"][str(sd)]["d0"]
    b_pairs = [mo_pl[i] for i in po_d0[:32]]
    s1_b = mul_fwd_np(V_all[[img_idx[q_to_img[p[0]]] for p in b_pairs]], Q_all[[q_idx[norm_q(q_by_id[p[0]]["question"])] for p in b_pairs]], init_sd)
    s2_b = mul_fwd_np(V_all[[img_idx[q_to_img[p[1]]] for p in b_pairs]], Q_all[[q_idx[norm_q(q_by_id[p[1]]["question"])] for p in b_pairs]], init_sd)
    yt1_b = np.zeros((32, n_cls), dtype=np.float32); yt2_b = np.zeros((32, n_cls), dtype=np.float32)
    for i, (q1, q2) in enumerate(b_pairs):
        for a, c in ans_cnts[q1].items():
            if a in v2i: yt1_b[i, v2i[a]] = soft_target_val(c)
        for a, c in ans_cnts[q2].items():
            if a in v2i: yt2_b[i, v2i[a]] = soft_target_val(c)
    c1_b = np.array([v2i[modal[p[0]]] for p in b_pairs])
    c2_b = np.array([v2i[modal[p[1]]] for p in b_pairs])
    ar_b = np.arange(32)
    m1_b = s1_b[ar_b, c1_b] - s1_b[ar_b, c2_b]
    m2_b = s2_b[ar_b, c2_b] - s2_b[ar_b, c1_b]
    obj_np = {
        "FULL": float(np.concatenate([bce_logits_sum_np(s1_b, yt1_b), bce_logits_sum_np(s2_b, yt2_b)]).mean()),
        "ENDPOINT": float((0.5 * (softplus_np(-m1_b) + softplus_np(-m2_b))).mean()),
        "RELATION": float(softplus_np(-0.5 * (m1_b + m2_b)).mean()),
    }
    max_obj_err = 0.0
    for obj_name, val_np in obj_np.items():
        dr_match = [d for d in diag_rows if d["arm"] == "Y-MATCH-O" and d["bg_regime"] == "BG128" and d["objective"] == obj_name and int(d["draw"]) == 0 and int(d["update"]) == 0]
        assert len(dr_match) == 3
        for dm in dr_match:
            max_obj_err = max(max_obj_err, abs(val_np - float(dm["loss_corr"])))
    assert max_obj_err <= 1e-4, f"Objective mismatch: {max_obj_err}"

    # Verify ALL 612 checkpoints in pure NumPy
    saved_npz = np.load(os.path.join(shard_dir, f"shard_s{sd}_probe_preds_private.npz"), allow_pickle=False)
    base_both = saved_npz["base_both"]
    np_keys = {str(k): i for i, k in enumerate(saved_npz["keys"])}
    replay128_bc = {}

    # Pass 1: REPLAY128 first (for exclusive/overlap identities)
    def ckpt_path_for(r: dict) -> str:
        if int(r["reused_a41c"]) == 1:
            nm = "REPLAY" if r["arm"] == "REPLAY128" else r["arm"]
            return os.path.join(CKPT_1C, f"{nm}__s{r['seed']}__d{r['draw']}__u{r['update']}.pt")
        return os.path.join(ckpt_dir, f"{r['run_id']}__u{r['update']}.pt")

    max_acc_err = 0.0
    max_bidir_err = 0.0
    n_verified = 0
    retained_u160_sha = {}
    new_paths_to_clean = []

    ordered_rows = [r for r in rows if r["arm"] == "REPLAY128"] + [r for r in rows if r["arm"] != "REPLAY128"]
    for r in ordered_rows:
        cp = ckpt_path_for(r)
        ck = torch.load(cp, map_location="cpu")
        sd_t = ck["state_dict"]
        for v in sd_t.values():
            assert torch.isfinite(v).all(), f"Non-finite weight in {cp}"
        if int(r["reused_a41c"]) == 0:
            up = int(r["update"])
            if up == 160 or (r["arm"] == "REPLAY64" and up == 80):
                retained_u160_sha[os.path.basename(cp)] = sha256_file(cp)
            else:
                new_paths_to_clean.append(cp)

        s1 = mul_fwd_np(V_all[vi1], Q_all[qi1], sd_t)
        s2 = mul_fwd_np(V_all[vi2], Q_all[qi2], sd_t)
        p1 = np.argmax(s1, axis=-1); p2 = np.argmax(s2, axis=-1)
        bc = np.array([(vocab[int(p1[i])] == y1_w[i]) and (vocab[int(p2[i])] == y2_w[i]) for i in range(len(p1))], dtype=bool)
        bidir = np.zeros(len(p1), dtype=bool)
        for i in range(len(p1)):
            if both_inv[i]:
                d1 = float(s1[i, y1_i[i]] - s1[i, y2_i[i]])
                d2 = float(s2[i, y1_i[i]] - s2[i, y2_i[i]])
                bidir[i] = (d1 > TIE_TOL) and (-d2 > TIE_TOL)

        up = int(r["update"])
        if r["arm"] == "REPLAY128":
            replay128_bc[up] = bc.copy()
        if up == 0:
            assert np.array_equal(bc, base_both), f"u0 mismatch on {r['run_id']}"
        key = f"{r['run_id']}__u{up}"
        assert np.array_equal(bc, saved_npz["preds"][np_keys[key]]), f"pred mask mismatch on {key}"

        rb = replay128_bc[up]
        for pref, m in masks:
            bcm = bc[m]; bbm = base_both[m]; rbm = rb[m]
            gained = bcm & ~bbm; lost = ~bcm & bbm
            rg = rbm & ~bbm; rl = ~rbm & bbm
            max_acc_err = max(max_acc_err, abs(float(bcm.mean()) - float(r[f"{pref}_pair_acc"])))
            max_bidir_err = max(max_bidir_err, abs(float(bidir[m].mean()) - float(r[f"{pref}_bidir_acc"])))
            assert int(gained.sum()) == int(r[f"{pref}_n_gained"])
            assert int(lost.sum()) == int(r[f"{pref}_n_lost"])
            assert int((gained & rg).sum()) == int(r[f"{pref}_gained_both_vs_r128"])
            assert int((gained & ~rg).sum()) == int(r[f"{pref}_gained_excl_arm_vs_r128"])
            assert int((~gained & rg).sum()) == int(r[f"{pref}_gained_excl_r128"])
            assert int((lost & rl).sum()) == int(r[f"{pref}_lost_both_vs_r128"])
            assert int((lost & ~rl).sum()) == int(r[f"{pref}_lost_excl_arm_vs_r128"])
            assert int((~lost & rl).sum()) == int(r[f"{pref}_lost_excl_r128"])
            assert abs((int(gained.sum()) - int(lost.sum())) / len(bcm) - float(r[f"{pref}_pair_gain"])) <= 1e-12
            assert abs((int(gained.sum()) - int(rg.sum()) - int(lost.sum()) + int(rl.sum())) / len(bcm) - float(r[f"{pref}_pair_gain_minus_replay128"])) <= 1e-12
        n_verified += 1

    assert max_acc_err == 0.0 and max_bidir_err == 0.0, f"errs: acc={max_acc_err}, bidir={max_bidir_err}"

    n_deleted = 0
    if args.cleanup_intermediates:
        for p in new_paths_to_clean:
            os.remove(p)
            n_deleted += 1

    out = {
        "schema_version": "paper_a_a4_1d_shard_verify_receipt_v1",
        "stage": "A4-1D",
        "seed": sd,
        "status": "A4_1D_SHARD_VERIFY_PASS",
        "generated_by": "acmmm/paper_a/a4_1d_verify_shard.py",
        "script_sha256": sha256_file(__file__),
        "cpu_only": True,
        "zero_a4_production_imports": True,
        "subsets_and_schedules_sha256": sub_sha,
        "n_checkpoints_verified_numpy": n_verified,
        "n_new_checkpoints_verified": 546,
        "n_reused_checkpoints_verified": 66,
        "max_pair_acc_err": max_acc_err,
        "max_bidir_acc_err": max_bidir_err,
        "max_u0_obj_err_np": max_obj_err,
        "u0_obj_np_match_o_d0": obj_np,
        "n_intermediates_deleted_after_verify": n_deleted,
        "n_retained_weight_files": len(retained_u160_sha),
        "retained_weights_sha256_manifest_count": len(retained_u160_sha),
        "elapsed_s": round(time.time() - t0, 2),
    }
    json.dump(out, open(os.path.join(shard_dir, f"shard_s{sd}_verify_receipt.json"), "w"), indent=2, sort_keys=True)
    json.dump(retained_u160_sha, open(os.path.join(shard_dir, f"shard_s{sd}_retained_sha256.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A4-1D VERIFY s{sd}: ckpts={n_verified}, acc_err={max_acc_err:.2e}, obj_err={max_obj_err:.2e}, deleted={n_deleted}, elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
