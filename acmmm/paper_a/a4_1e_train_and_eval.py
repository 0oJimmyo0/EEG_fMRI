"""A4-1E — Real VQA Corrective Coverage vs Repetition at Fixed Exposure.

Executes 90 new runs (Y-RANDOM, BG128, FULL, k in [256,512,1024], alpha in [0.10,0.50],
5 seeds x 3 draws) and merges with 30 reused A4-1D k128 runs + 5 reused REPLAY128 controls
= 125 runs x 6 checkpoints = 750 rows.

Saves all 6 checkpoints per new run for standalone zero-import NumPy verification before cleanup.
Development role stays UNOPENED/SEALED.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import re
import time
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
A40_RAW = os.path.join(DATA, "paper_a-a4_0", "raw_meta")
A41A_MAN = os.path.join(DATA, "paper_a-a4_1a", "a4_1a_manifests_seed42_private.json")
A41B = os.path.join(DATA, "paper_a-a4_1b")
CKPT_1B = os.path.join(A41B, "checkpoints")
A41C = os.path.join(DATA, "paper_a-a4_1c")
CKPT_1C = os.path.join(A41C, "checkpoints")
A41D = os.path.join(DATA, "paper_a-a4_1d")
A41E = os.path.join(DATA, "paper_a-a4_1e")
CKPT_OUT = os.path.join(A41E, "checkpoints")

SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = [0, 1, 2]
NEW_KS = [256, 512, 1024]
ALL_KS = [128, 256, 512, 1024]
ALPHAS = [0.10, 0.50]
UPDATES = 160
SAVE_UPDATES = [0, 10, 20, 40, 80, 160]
BATCH_PAIRS = 32
TIE_TOL = 1e-6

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
    "wouldn'tve": "wouldn't've", "yall": "y'all", "yall'll": "y'all'll", "yallll": "y'all'll",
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


def official_loo_from_count(c: int) -> float:
    return float((c * min(1.0, max(0, c - 1) / 3.0) + (10 - c) * min(1.0, c / 3.0)) / 10.0)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class MULHead(nn.Module):
    def __init__(self, n_cls: int = 3000):
        super().__init__()
        self.pv = nn.Linear(512, 512)
        self.lnv = nn.LayerNorm(512)
        self.pq = nn.Linear(512, 512)
        self.lnq = nn.LayerNorm(512)
        self.cls = nn.Linear(1536, n_cls)

    def forward(self, v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        hv = F.gelu(self.lnv(self.pv(v)))
        hq = F.gelu(self.lnq(self.pq(q)))
        return self.cls(torch.cat([hv, hq, hv * hq], dim=-1))


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(CKPT_OUT, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    sub_path = os.path.join(A41E, "a4_1e_subsets_and_schedules_private.json")
    sub_sha = sha256_file(sub_path)
    sub_data = json.load(open(sub_path))
    bg_qids = [int(q) for q in sub_data["bg_qids"]]
    vocab = json.load(open(os.path.join(A41B, "b40_s42_bg_vocab3000_private.json")))
    v2i = {w: i for i, w in enumerate(vocab)}
    n_cls = len(vocab)

    v_npz = np.load(os.path.join(A41B, "clip_vitb16_images_fp16_private.npz"), allow_pickle=False)
    img_idx = {int(iid): i for i, iid in enumerate(v_npz["image_ids"])}
    V_t = torch.from_numpy(v_npz["embeddings"].astype(np.float32)).to(device)
    q_idx = {s: i for i, s in enumerate(json.load(open(os.path.join(A41B, "clip_norm_questions_index_private.json"))))}
    Q_t = torch.from_numpy(np.load(os.path.join(A41B, "clip_vitb16_q_embs_fp16_private.npy")).astype(np.float32)).to(device)

    ir = {int(k): v for k, v in json.load(open(A41A_MAN))["B40"].items()}
    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Questions_Train_mscoco.zip")) as zf:
        qs = json.loads(zf.read("v2_OpenEnded_mscoco_train2014_questions.json"))["questions"]
    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Annotations_Train_mscoco.zip")) as zf:
        anns = json.loads(zf.read("v2_mscoco_train2014_annotations.json"))["annotations"]
    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Complementary_Pairs_Train_mscoco.zip")) as zf:
        pairs = json.loads(zf.read("v2_mscoco_train2014_complementary_pairs.json"))

    q_by_id = {int(q["question_id"]): q for q in qs}
    a_by_id = {int(a["question_id"]): a for a in anns}
    bg_q_set = {norm_q(q_by_id[q]["question"]) for q in bg_qids}

    nc, ans_cnts, modal, mcnt, uniq = {}, {}, {}, {}, {}
    for qid, q in q_by_id.items():
        if ir[int(q["image_id"])] not in ("background", "candidate", "probe"):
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

    def build_targets_tensor(qids_list: list[int]) -> torch.Tensor:
        y = np.zeros((len(qids_list), n_cls), dtype=np.float32)
        for i, qid in enumerate(qids_list):
            for ans, cnt in ans_cnts[qid].items():
                ci = v2i.get(ans)
                if ci is not None:
                    y[i, ci] = soft_target_val(cnt)
        return torch.from_numpy(y).to(device)

    seen_e, probe_pairs = set(), []
    for q1, q2 in pairs:
        q1, q2 = int(q1), int(q2); ek = (min(q1, q2), max(q1, q2))
        if ek in seen_e: continue
        seen_e.add(ek)
        if ir[int(q_by_id[q1]["image_id"])] != "probe" or ir[int(q_by_id[q2]["image_id"])] != "probe": continue
        if uniq[q1] and uniq[q2] and mcnt[q1] >= 7 and mcnt[q2] >= 7 and modal[q1] != modal[q2]:
            probe_pairs.append(ek)
    probe_pairs.sort()

    def make_pair_pack(plist: list[tuple[int, int]]):
        q1s = [p[0] for p in plist]; q2s = [p[1] for p in plist]
        vi1 = torch.tensor([img_idx[int(q_by_id[q]["image_id"])] for q in q1s], dtype=torch.long, device=device)
        qi1 = torch.tensor([q_idx[norm_q(q_by_id[q]["question"])] for q in q1s], dtype=torch.long, device=device)
        vi2 = torch.tensor([img_idx[int(q_by_id[q]["image_id"])] for q in q2s], dtype=torch.long, device=device)
        qi2 = torch.tensor([q_idx[norm_q(q_by_id[q]["question"])] for q in q2s], dtype=torch.long, device=device)
        y1_w = [modal[q] for q in q1s]; y2_w = [modal[q] for q in q2s]
        y1_i = np.array([v2i.get(w, -1) for w in y1_w], dtype=np.int64)
        y2_i = np.array([v2i.get(w, -1) for w in y2_w], dtype=np.int64)
        is_yn = np.array([a_by_id[p[0]]["answer_type"] == "yes/no" and a_by_id[p[1]]["answer_type"] == "yes/no" and {y1_w[i], y2_w[i]} == {"yes", "no"} for i, p in enumerate(plist)], dtype=bool)
        is_rep = np.array([norm_q(q_by_id[p[0]]["question"]) in bg_q_set for p in plist], dtype=bool)
        return {"plist": plist, "q1s": q1s, "q2s": q2s, "vi1": vi1, "qi1": qi1, "vi2": vi2, "qi2": qi2, "y1_w": y1_w, "y2_w": y2_w, "y1_i": y1_i, "y2_i": y2_i, "both_inv": (y1_i >= 0) & (y2_i >= 0), "is_yn": is_yn, "is_rep": is_rep}

    probe_pack = make_pair_pack(probe_pairs)
    probe_y1_t = build_targets_tensor(probe_pack["q1s"])
    probe_y2_t = build_targets_tensor(probe_pack["q2s"])
    bg_vi_all = np.array([img_idx[int(q_by_id[q]["image_id"])] for q in bg_qids], dtype=np.int64)
    bg_qi_all = np.array([q_idx[norm_q(q_by_id[q]["question"])] for q in bg_qids], dtype=np.int64)

    @torch.no_grad()
    def eval_pack(model, pack, yt1, yt2):
        n_p = len(pack["plist"])
        both_c = np.zeros(n_p, dtype=bool)
        vqa_p = np.zeros(n_p, dtype=np.float64)
        bidir_ok = np.zeros(n_p, dtype=bool)
        R_arr = np.zeros(n_p, dtype=np.float64)
        absB_arr = np.zeros(n_p, dtype=np.float64)
        bce_arr = np.zeros(n_p, dtype=np.float64)
        for i0 in range(0, n_p, 512):
            i1 = min(n_p, i0 + 512)
            s1 = model(V_t[pack["vi1"][i0:i1]], Q_t[pack["qi1"][i0:i1]])
            s2 = model(V_t[pack["vi2"][i0:i1]], Q_t[pack["qi2"][i0:i1]])
            b1 = F.binary_cross_entropy_with_logits(s1, yt1[i0:i1], reduction="none").sum(-1).cpu().numpy()
            b2 = F.binary_cross_entropy_with_logits(s2, yt2[i0:i1], reduction="none").sum(-1).cpu().numpy()
            bce_arr[i0:i1] = 0.5 * (b1 + b2)
            s1_n, s2_n = s1.cpu().numpy(), s2.cpu().numpy()
            p1, p2 = np.argmax(s1_n, -1), np.argmax(s2_n, -1)
            for j in range(i1 - i0):
                idx_p = i0 + j
                pw1, pw2 = vocab[int(p1[j])], vocab[int(p2[j])]
                both_c[idx_p] = (pw1 == pack["y1_w"][idx_p]) and (pw2 == pack["y2_w"][idx_p])
                vqa_p[idx_p] = 0.5 * (official_loo_from_count(ans_cnts[pack["q1s"][idx_p]].get(pw1, 0)) + official_loo_from_count(ans_cnts[pack["q2s"][idx_p]].get(pw2, 0)))
                if pack["both_inv"][idx_p]:
                    c1, c2 = int(pack["y1_i"][idx_p]), int(pack["y2_i"][idx_p])
                    d1 = float(s1_n[j, c1] - s1_n[j, c2])
                    d2 = float(s2_n[j, c1] - s2_n[j, c2])
                    R_arr[idx_p] = 0.5 * (d1 - d2)
                    absB_arr[idx_p] = abs(0.5 * (d1 + d2))
                    bidir_ok[idx_p] = (d1 > TIE_TOL) and (-d2 > TIE_TOL)
        return {"both_c": both_c, "vqa_p": vqa_p, "bidir_ok": bidir_ok, "R": R_arr, "absB": absB_arr, "bce": bce_arr}

    def summarize_mask(ev, mask, base_both, replay_both=None):
        bc = ev["both_c"][mask]; bb = base_both[mask]
        gained = bc & ~bb; lost = ~bc & bb
        d = {
            "n": int(mask.sum()),
            "pair_acc": float(bc.mean()),
            "pair_gain": float(bc.mean() - bb.mean()),
            "vqa": float(ev["vqa_p"][mask].mean()),
            "bidir_acc": float(ev["bidir_ok"][mask].mean()),
            "bce": float(ev["bce"][mask].mean()),
            "R_mean": float(ev["R"][mask].mean()),
            "absB_mean": float(ev["absB"][mask].mean()),
            "n_gained": int(gained.sum()),
            "n_lost": int(lost.sum()),
            "mastered_ret": float(bc[bb].mean()) if bb.any() else 0.0,
            "failure_repair_rate": float(gained.sum() / (~bb).sum()) if (~bb).any() else 0.0,
        }
        if replay_both is not None:
            d["pair_gain_minus_replay128"] = float(bc.mean() - replay_both[mask].mean())
        return d

    all_rows = []
    pred_keys = []
    pred_arrs = []
    sel_pred_keys = []
    sel_pred_arrs = []
    n_new_runs = 0
    n_new_ckpts = 0

    yn_m = probe_pack["is_yn"]
    yn_rep_m = yn_m & probe_pack["is_rep"]
    yn_uns_m = yn_m & ~probe_pack["is_rep"]
    all_m = np.ones(len(probe_pairs), dtype=bool)
    masks = [("p_yn", yn_m), ("p_all", all_m), ("p_yn_rep", yn_rep_m), ("p_yn_uns", yn_uns_m)]

    for sd in SEEDS:
        base_sd = torch.load(os.path.join(CKPT_1B, f"MUL__s{sd}__ep10.pt"), map_location="cpu")["state_dict"]
        m0 = MULHead(n_cls).to(device); m0.load_state_dict(base_sd); m0.eval()
        base_p_both = eval_pack(m0, probe_pack, probe_y1_t, probe_y2_t)["both_c"]

        bg_main_idx = sub_data["bg_schedules"][str(sd)]["bg_main_64"]
        bg_extra_idx = sub_data["bg_schedules"][str(sd)]["bg_extra_64"]
        needed_bg = sorted({int(x) for row in bg_main_idx for x in row} | {int(x) for row in bg_extra_idx for x in row})
        bg_sparse = {bi: [(v2i[ans], soft_target_val(cnt)) for ans, cnt in ans_cnts[bg_qids[bi]].items() if ans in v2i] for bi in needed_bg}

        def build_bg_targets(bi_arr: np.ndarray) -> torch.Tensor:
            y = np.zeros((len(bi_arr), n_cls), dtype=np.float32)
            for i, bi in enumerate(bi_arr):
                for ci, val in bg_sparse[int(bi)]:
                    y[i, ci] = val
            return torch.from_numpy(y).to(device)

        # Load verified A4-1D REPLAY128 & k128 rows + probe masks
        r1d_rows = list(csv.DictReader(open(os.path.join(A41D, f"shard_s{sd}", f"shard_s{sd}_results.csv"))))
        r1d_npz = np.load(os.path.join(A41D, f"shard_s{sd}", f"shard_s{sd}_probe_preds_private.npz"), allow_pickle=False)
        r1d_kmap = {str(k): i for i, k in enumerate(r1d_npz["keys"])}
        replay128_preds = {}

        for up in SAVE_UPDATES:
            rk = f"REPLAY128__BG128__NONE__a0.00__s{sd}__d0__u{up}"
            replay128_preds[up] = r1d_npz["preds"][r1d_kmap[rk]].astype(bool)
            src = next(r for r in r1d_rows if r["run_id"] == f"REPLAY128__BG128__NONE__a0.00__s{sd}__d0" and int(r["update"]) == up)
            row = {
                "run_id": src["run_id"], "arm": "REPLAY128", "k": 0, "alpha": 0.0,
                "seed": sd, "draw": 0, "update": up, "reused_a41d": 1,
                "unique_pairs_seen": 0, "rep_min": 0, "rep_max": 0, "rep_mean": 0.0,
                "sel_pair_acc": "", "exposed_only_pair_acc": "", "common_k128_pair_acc": "",
            }
            for pref, _ in masks:
                for mk in ("n", "pair_acc", "pair_gain", "vqa", "bidir_acc", "bce", "R_mean", "absB_mean", "n_gained", "n_lost", "mastered_ret", "failure_repair_rate", "pair_gain_minus_replay128"):
                    row[f"{pref}_{mk}"] = src[f"{pref}_{mk}"]
            all_rows.append(row)
            pred_keys.append(rk); pred_arrs.append(replay128_preds[up])

        # Reused k128 rows (exact exposure counts verified from historical pair_orders)
        for alpha in ALPHAS:
            for dr in DRAWS:
                ord128 = sub_data["pair_orders"][str(sd)][f"d{dr}"]["k128"]
                rid_src = f"Y-RANDOM__BG128__FULL__a{alpha:.2f}__s{sd}__d{dr}"
                rid_out = f"Y-RANDOM__k128__a{alpha:.2f}__s{sd}__d{dr}"
                for up in SAVE_UPDATES:
                    cnts = np.bincount(np.array(ord128[:up * BATCH_PAIRS], dtype=np.int64), minlength=128)
                    uniq_seen = int((cnts > 0).sum())
                    src = next(r for r in r1d_rows if r["run_id"] == rid_src and int(r["update"]) == up)
                    pr = r1d_npz["preds"][r1d_kmap[f"{rid_src}__u{up}"]].astype(bool)
                    row = {
                        "run_id": rid_out, "arm": "Y-RANDOM", "k": 128, "alpha": alpha,
                        "seed": sd, "draw": dr, "update": up, "reused_a41d": 1,
                        "unique_pairs_seen": uniq_seen, "rep_min": int(cnts.min()), "rep_max": int(cnts.max()), "rep_mean": float(cnts.mean()),
                        "sel_pair_acc": src["sel_pair_acc"],
                        "exposed_only_pair_acc": src["sel_pair_acc"] if uniq_seen == 128 else "",
                        "common_k128_pair_acc": src["sel_pair_acc"],
                    }
                    for pref, _ in masks:
                        for mk in ("n", "pair_acc", "pair_gain", "vqa", "bidir_acc", "bce", "R_mean", "absB_mean", "n_gained", "n_lost", "mastered_ret", "failure_repair_rate", "pair_gain_minus_replay128"):
                            row[f"{pref}_{mk}"] = src[f"{pref}_{mk}"]
                    all_rows.append(row)
                    pred_keys.append(f"{rid_out}__u{up}"); pred_arrs.append(pr)

        # New runs: k in [256, 512, 1024] x alpha in [0.10, 0.50] x 3 draws = 18 runs/seed
        for dr in DRAWS:
            for ksz in NEW_KS:
                sel_pairs = [(int(p[0]), int(p[1])) for p in sub_data["subsets"][str(sd)][f"d{dr}"][f"k{ksz}"]]
                sp = make_pair_pack(sel_pairs)
                sy1 = build_targets_tensor(sp["q1s"])
                sy2 = build_targets_tensor(sp["q2s"])
                po = sub_data["pair_orders"][str(sd)][f"d{dr}"][f"k{ksz}"]

                for alpha in ALPHAS:
                    rid = f"Y-RANDOM__k{ksz}__a{alpha:.2f}__s{sd}__d{dr}"
                    model = MULHead(n_cls).to(device); model.load_state_dict(base_sd)
                    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

                    def save_eval(up: int):
                        nonlocal n_new_ckpts
                        model.eval()
                        torch.save({
                            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "run_id": rid, "k": ksz, "alpha": alpha, "seed": sd, "draw": dr, "update": up,
                        }, os.path.join(CKPT_OUT, f"{rid}__u{up}.pt"))
                        n_new_ckpts += 1
                        cnts = np.bincount(np.array(po[:up * BATCH_PAIRS], dtype=np.int64), minlength=ksz)
                        exp_mask = cnts > 0
                        uniq_seen = int(exp_mask.sum())
                        ep = eval_pack(model, probe_pack, probe_y1_t, probe_y2_t)
                        es = eval_pack(model, sp, sy1, sy2)
                        rb = replay128_preds[up]
                        row = {
                            "run_id": rid, "arm": "Y-RANDOM", "k": ksz, "alpha": alpha,
                            "seed": sd, "draw": dr, "update": up, "reused_a41d": 0,
                            "unique_pairs_seen": uniq_seen, "rep_min": int(cnts.min()), "rep_max": int(cnts.max()), "rep_mean": float(cnts.mean()),
                            "sel_pair_acc": float(es["both_c"].mean()),
                            "exposed_only_pair_acc": float(es["both_c"][exp_mask].mean()) if uniq_seen > 0 else "",
                            "common_k128_pair_acc": float(es["both_c"][:128].mean()),
                        }
                        for pref, m in masks:
                            d = summarize_mask(ep, m, base_p_both, rb)
                            for mk, mv in d.items():
                                row[f"{pref}_{mk}"] = mv
                        all_rows.append(row)
                        pred_keys.append(f"{rid}__u{up}"); pred_arrs.append(ep["both_c"].astype(np.bool_))
                        if up in (80, 160):
                            sel_pred_keys.append(f"{rid}__u{up}"); sel_pred_arrs.append(es["both_c"].astype(np.bool_))

                    save_eval(0)
                    for up in range(1, UPDATES + 1):
                        model.train()
                        bi_all = np.concatenate([np.array(bg_main_idx[up - 1], dtype=np.int64), np.array(bg_extra_idx[up - 1], dtype=np.int64)])
                        pidx = np.array(po[(up - 1) * BATCH_PAIRS:up * BATCH_PAIRS], dtype=np.int64)
                        pidx_t = torch.from_numpy(pidx).to(device)
                        vb = V_t[torch.from_numpy(bg_vi_all[bi_all]).to(device)]
                        qb = Q_t[torch.from_numpy(bg_qi_all[bi_all]).to(device)]
                        yb = build_bg_targets(bi_all)
                        vc = torch.cat([V_t[sp["vi1"][pidx_t]], V_t[sp["vi2"][pidx_t]]], dim=0)
                        qc = torch.cat([Q_t[sp["qi1"][pidx_t]], Q_t[sp["qi2"][pidx_t]]], dim=0)
                        yc = torch.cat([sy1[pidx_t], sy2[pidx_t]], dim=0)
                        opt.zero_grad(set_to_none=True)
                        lb = F.binary_cross_entropy_with_logits(model(vb, qb), yb, reduction="none").sum(-1).mean()
                        lc = F.binary_cross_entropy_with_logits(model(vc, qc), yc, reduction="none").sum(-1).mean()
                        loss = (1.0 - alpha) * lb + alpha * lc
                        loss.backward()
                        opt.step()
                        if up in SAVE_UPDATES:
                            save_eval(up)
                    n_new_runs += 1
        print(f"Completed seed {sd} (cum new_runs={n_new_runs}, new_ckpts={n_new_ckpts})", flush=True)

    assert len(all_rows) == 750, f"Expected 750 rows, got {len(all_rows)}"
    with open(os.path.join(P, "A4_1E_RESULTS_ALL_750.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
    np.savez_compressed(
        os.path.join(A41E, "a4_1e_probe_preds_private.npz"),
        keys=np.array(pred_keys), preds=np.stack(pred_arrs, axis=0),
        sel_keys=np.array(sel_pred_keys),
        is_yn=yn_m, is_rep=probe_pack["is_rep"],
    )

    rcpt = {
        "schema_version": "paper_a_a4_1e_run_receipt_v1",
        "stage": "A4-1E",
        "status": "A4_1E_RUN_COMPLETE",
        "date": "2026-12-31",
        "generated_by": "acmmm/paper_a/a4_1e_train_and_eval.py",
        "script_sha256": sha256_file(__file__),
        "subsets_and_schedules_sha256": sub_sha,
        "development_role_status": "UNOPENED_SEALED",
        "n_new_runs": n_new_runs,
        "n_new_checkpoints": n_new_ckpts,
        "n_reused_k128_runs": 30,
        "n_reused_replay128_runs": 5,
        "n_total_rows": len(all_rows),
        "elapsed_s": round(time.time() - t0, 2),
    }
    json.dump(rcpt, open(os.path.join(R, "A4_1E_RUN_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A4-1E RUN: new_runs={n_new_runs}, new_ckpts={n_new_ckpts}, total_rows={len(all_rows)}, elapsed={rcpt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
