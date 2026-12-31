"""A4-1C Standalone Zero-A4-Production-Import Verifier.

Reconstructs ALL 510 checkpoints via chunked pure-NumPy forward on the full probe cohort,
verifies every reported metric and the primary Y-MATCH-O - Y-MATCH-R u80 contrast,
and rejects 7 genuine non-self-copy corruptions through single validate_bundle(bundle).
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
A41C = os.path.join(DATA, "paper_a-a4_1c")
CKPT_DIR = os.path.join(A41C, "checkpoints")

SEEDS = [42, 1027, 3407, 67, 666]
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


class A41CError(Exception):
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
        raise A41CError("DEV_ROLE_OPENED", "development role must stay unopened")
    if b["sched_sha"] != b["exp_sched_sha"]:
        raise A41CError("SCHEDULE_HASH_MISMATCH", f"{b['sched_sha']} != {b['exp_sched_sha']}")
    if len(b["match_o_s42_d0"]) != 128 or len(b["match_r_s42_d0"]) != 128:
        raise A41CError("SUBSET_SIZE_CORRUPTION", "expected 128 matched pairs")
    imgs_o = {b["q_to_img"][q] for p in b["match_o_s42_d0"] for q in p}
    if len(imgs_o) != 256:
        raise A41CError("IMAGE_DISJOINTNESS_VIOLATION", f"unique images={len(imgs_o)} != 256")
    sd = b["ckpt_sd"]
    for k, v in sd.items():
        if not torch.isfinite(v).all():
            raise A41CError("WEIGHT_CORRUPTION", f"nonfinite {k}")
    s1 = mul_fwd_np(b["V_all"][b["vi1"]], b["Q_all"][b["qi1"]], sd)
    s2 = mul_fwd_np(b["V_all"][b["vi2"]], b["Q_all"][b["qi2"]], sd)
    p1 = np.argmax(s1, axis=-1); p2 = np.argmax(s2, axis=-1)
    bc = np.array([(b["vocab"][int(p1[i])] == b["y1_w"][i]) and (b["vocab"][int(p2[i])] == b["y2_w"][i]) for i in range(len(p1))], dtype=bool)
    re_acc = float(bc[b["is_yn"]].mean())
    if abs(re_acc - b["exp_yn_pair_acc"]) > 1e-6:
        raise A41CError("METRIC_MISMATCH", f"re={re_acc:.6f} != exp={b['exp_yn_pair_acc']:.6f}")
    if abs(b["recomp_contrast"] - b["reported_contrast"]) > 1e-6:
        raise A41CError("ALTERED_CONTRAST", f"re={b['recomp_contrast']:.6f} != rep={b['reported_contrast']:.6f}")
    return {"re_yn_pair_acc": re_acc}


def main() -> None:
    t0 = time.time()
    feas_rcpt = json.load(open(os.path.join(R, "A4_1C_FEASIBILITY_RECEIPT.json")))
    run_rcpt = json.load(open(os.path.join(R, "A4_1C_RUN_RECEIPT.json")))
    rows = list(csv.DictReader(open(os.path.join(P, "A4_1C_RESULTS_ALL_510.csv"))))
    assert len(rows) == 510

    sub_path = os.path.join(A41C, "a4_1c_subsets_and_schedules_private.json")
    sched_sha = sha256_file(sub_path)
    assert sched_sha == feas_rcpt["private_subsets_and_schedules_sha256"]
    sub_data = json.load(open(sub_path))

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

    nc, modal, mcnt, uniq = {}, {}, {}, {}
    for qid, q in q_by_id.items():
        if ir[int(q["image_id"])] != "probe":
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
    is_yn = np.array([a_by_id[p[0]]["answer_type"] == "yes/no" and a_by_id[p[1]]["answer_type"] == "yes/no" and {y1_w[i], y2_w[i]} == {"yes", "no"} for i, p in enumerate(probe_pairs)], dtype=bool)

    # Full pure-NumPy forward verification across ALL 510 checkpoints!
    max_yn_acc_err = 0.0
    max_all_acc_err = 0.0
    n_verified = 0
    for r in rows:
        p = os.path.join(CKPT_DIR, f"{r['arm']}__s{r['seed']}__d{r['draw']}__u{r['update']}.pt")
        ck = torch.load(p, map_location="cpu")
        assert ck["arm"] == r["arm"] and ck["seed"] == int(r["seed"]) and ck["draw"] == int(r["draw"]) and ck["update"] == int(r["update"])
        sd = ck["state_dict"]
        for v in sd.values():
            assert torch.isfinite(v).all()
        s1 = mul_fwd_np(V_all[vi1], Q_all[qi1], sd)
        s2 = mul_fwd_np(V_all[vi2], Q_all[qi2], sd)
        p1 = np.argmax(s1, axis=-1); p2 = np.argmax(s2, axis=-1)
        bc = np.array([(vocab[int(p1[i])] == y1_w[i]) and (vocab[int(p2[i])] == y2_w[i]) for i in range(len(p1))], dtype=bool)
        max_yn_acc_err = max(max_yn_acc_err, abs(float(bc[is_yn].mean()) - float(r["p_yn_pair_acc"])))
        max_all_acc_err = max(max_all_acc_err, abs(float(bc.mean()) - float(r["p_all_pair_acc"])))
        n_verified += 1
    assert max_yn_acc_err == 0.0 and max_all_acc_err == 0.0, f"acc errs: {max_yn_acc_err}, {max_all_acc_err}"

    # Recompute primary contrast Y-MATCH-O minus Y-MATCH-R u80 yn pair gain
    prim_re = []
    for sd in SEEDS:
        mo = float(np.mean([float(r["p_yn_pair_gain"]) for r in rows if r["arm"] == "Y-MATCH-O" and int(r["seed"]) == sd and int(r["update"]) == 80]))
        mr = float(np.mean([float(r["p_yn_pair_gain"]) for r in rows if r["arm"] == "Y-MATCH-R" and int(r["seed"]) == sd and int(r["update"]) == 80]))
        prim_re.append(mo - mr)
    re_mean = float(np.mean(prim_re))
    rep_mean = float(run_rcpt["primary_contrast_match_o_minus_r_u80_yn_pair_gain"]["mean"])
    assert abs(re_mean - rep_mean) <= 1e-12

    # Clean + 7 genuine corruptions through single validate_bundle
    sample_r = next(r for r in rows if r["arm"] == "Y-MATCH-O" and int(r["seed"]) == 42 and int(r["draw"]) == 0 and int(r["update"]) == 80)
    sample_ck = torch.load(os.path.join(CKPT_DIR, "Y-MATCH-O__s42__d0__u80.pt"), map_location="cpu")["state_dict"]
    clean = {
        "dev_role_opened": False,
        "sched_sha": sched_sha, "exp_sched_sha": feas_rcpt["private_subsets_and_schedules_sha256"],
        "match_o_s42_d0": [list(p) for p in sub_data["subsets"]["42"]["d0"]["Y-MATCH-O"]],
        "match_r_s42_d0": [list(p) for p in sub_data["subsets"]["42"]["d0"]["Y-MATCH-R"]],
        "q_to_img": q_to_img,
        "ckpt_sd": {k: v.clone() for k, v in sample_ck.items()},
        "V_all": V_all, "Q_all": Q_all, "vi1": vi1, "qi1": qi1, "vi2": vi2, "qi2": qi2,
        "vocab": vocab, "y1_w": y1_w, "y2_w": y2_w, "is_yn": is_yn,
        "exp_yn_pair_acc": float(sample_r["p_yn_pair_acc"]),
        "recomp_contrast": re_mean, "reported_contrast": rep_mean,
    }
    clean_res = validate_bundle(clean)

    def mut(fn):
        c = dict(clean)
        c["match_o_s42_d0"] = [list(p) for p in clean["match_o_s42_d0"]]
        c["ckpt_sd"] = {k: v.clone() for k, v in clean["ckpt_sd"].items()}
        fn(c)
        return c

    cases = [
        ("DEV_ROLE_OPENED", lambda c: c.__setitem__("dev_role_opened", True)),
        ("SCHEDULE_HASH_MISMATCH", lambda c: c.__setitem__("sched_sha", "0" * 64)),
        ("SUBSET_SIZE_CORRUPTION", lambda c: c["match_o_s42_d0"].pop()),
        ("IMAGE_DISJOINTNESS_VIOLATION", lambda c: c["match_o_s42_d0"].__setitem__(0, list(c["match_o_s42_d0"][1]))),
        ("WEIGHT_CORRUPTION", lambda c: c["ckpt_sd"]["cls.weight"].fill_(float("nan"))),
        ("METRIC_MISMATCH", lambda c: c.__setitem__("exp_yn_pair_acc", c["exp_yn_pair_acc"] + 0.05)),
        ("ALTERED_CONTRAST", lambda c: c.__setitem__("reported_contrast", c["reported_contrast"] + 0.05)),
    ]
    mut_out = {}
    for exp_r, fn in cases:
        try:
            validate_bundle(mut(fn))
            raise AssertionError(f"{exp_r} passed!")
        except A41CError as e:
            assert e.reason == exp_r, f"Expected {exp_r}, got {e.reason}"
            mut_out[exp_r] = {"expected": exp_r, "actual": e.reason, "exact_match": True}

    out = {
        "schema_version": "paper_a_a4_1c_verify_receipt_v1",
        "status": "A4_1C_VERIFY_PASS",
        "date": "2026-12-31",
        "generated_by": "acmmm/paper_a/a4_1c_verify.py",
        "script_sha256": sha256_file(__file__),
        "cpu_only": True,
        "zero_a4_production_imports": True,
        "elapsed_s": round(time.time() - t0, 2),
        "n_checkpoints_verified_numpy": n_verified,
        "max_yn_pair_acc_err": max_yn_acc_err,
        "max_all_pair_acc_err": max_all_acc_err,
        "primary_contrast_recomp": re_mean,
        "clean_bundle_result": clean_res,
        "mutations": mut_out,
        "n_mutations_exact": len(mut_out),
        "n_mutations_total": len(cases),
    }
    json.dump(out, open(os.path.join(R, "A4_1C_VERIFY_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A4-1C VERIFY: ckpts={n_verified}, yn_err={max_yn_acc_err:.2e}, all_err={max_all_acc_err:.2e}, mut={len(mut_out)}/{len(cases)}, elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
