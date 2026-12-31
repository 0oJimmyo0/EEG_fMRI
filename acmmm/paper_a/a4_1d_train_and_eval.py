"""A4-1D Per-Seed Shard Runner — R1-R4 Corrective Learning Revisions.

Executes for one init seed:
- 90 new BG128 corrective runs: (Y-LOSS x1, Y-RANDOM/Y-MATCH-O/Y-MATCH-R x3) x (FULL/ENDPOINT/RELATION) x (alpha 0.02/0.10/0.50)
- 1 new REPLAY64 control run (using exact bg_main_64)
- Re-evaluates (no retraining) reused A4-1C REPLAY128 (1 run) and BG64/FULL/0.50 (10 runs) for identical metrics,
  exclusive/overlap identities vs REPLAY128, and u0/u20/u80 gradient/displacement diagnostics.

Saves all 6 checkpoints [0,10,20,40,80,160] per new run for full standalone zero-import NumPy verification
before intermediate cleanup. Development role stays UNOPENED/SEALED.
"""
from __future__ import annotations

import argparse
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
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
A40_RAW = os.path.join(DATA, "paper_a-a4_0", "raw_meta")
A41A_MAN = os.path.join(DATA, "paper_a-a4_1a", "a4_1a_manifests_seed42_private.json")
A41B = os.path.join(DATA, "paper_a-a4_1b")
CKPT_1B = os.path.join(A41B, "checkpoints")
A41C = os.path.join(DATA, "paper_a-a4_1c")
CKPT_1C = os.path.join(A41C, "checkpoints")
A41D = os.path.join(DATA, "paper_a-a4_1d")

DRAWS = [0, 1, 2]
SUB_ARMS = [("Y-LOSS", [0]), ("Y-RANDOM", DRAWS), ("Y-MATCH-O", DRAWS), ("Y-MATCH-R", DRAWS)]
OBJECTIVES = ["FULL", "ENDPOINT", "RELATION"]
ALPHAS = [0.02, 0.10, 0.50]
UPDATES = 160
SAVE_UPDATES = [0, 10, 20, 40, 80, 160]
DIAG_UPDATES = [0, 20, 80]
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


def flat_grad(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1) for p in model.parameters()])


def flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def compute_corr_loss(model, V_t, Q_t, sel_pack, pidx_t, sel_y1_t, sel_y2_t, obj: str) -> torch.Tensor:
    if obj == "FULL":
        vc = torch.cat([V_t[sel_pack["vi1"][pidx_t]], V_t[sel_pack["vi2"][pidx_t]]], dim=0)
        qc = torch.cat([Q_t[sel_pack["qi1"][pidx_t]], Q_t[sel_pack["qi2"][pidx_t]]], dim=0)
        yc = torch.cat([sel_y1_t[pidx_t], sel_y2_t[pidx_t]], dim=0)
        return F.binary_cross_entropy_with_logits(model(vc, qc), yc, reduction="none").sum(-1).mean()
    s1 = model(V_t[sel_pack["vi1"][pidx_t]], Q_t[sel_pack["qi1"][pidx_t]])
    s2 = model(V_t[sel_pack["vi2"][pidx_t]], Q_t[sel_pack["qi2"][pidx_t]])
    y1_it = sel_pack["y1_it"][pidx_t]
    y2_it = sel_pack["y2_it"][pidx_t]
    ar = torch.arange(pidx_t.shape[0], device=s1.device)
    m1 = s1[ar, y1_it] - s1[ar, y2_it]
    m2 = s2[ar, y2_it] - s2[ar, y1_it]
    if obj == "ENDPOINT":
        return (0.5 * (F.softplus(-m1) + F.softplus(-m2))).mean()
    if obj == "RELATION":
        return F.softplus(-0.5 * (m1 + m2)).mean()
    raise ValueError(f"Unknown objective: {obj}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    sd = args.seed

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shard_dir = os.path.join(A41D, f"shard_s{sd}")
    ckpt_out_dir = os.path.join(shard_dir, "checkpoints")
    os.makedirs(ckpt_out_dir, exist_ok=True)

    sub_path = os.path.join(A41C, "a4_1c_subsets_and_schedules_private.json")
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

    # Full eligible probe pairs (development stays UNOPENED!)
    seen_e, probe_pairs = set(), []
    for q1, q2 in pairs:
        q1, q2 = int(q1), int(q2)
        ek = (min(q1, q2), max(q1, q2))
        if ek in seen_e:
            continue
        seen_e.add(ek)
        if ir[int(q_by_id[q1]["image_id"])] != "probe" or ir[int(q_by_id[q2]["image_id"])] != "probe":
            continue
        if uniq[q1] and uniq[q2] and mcnt[q1] >= 7 and mcnt[q2] >= 7 and modal[q1] != modal[q2]:
            probe_pairs.append(ek)
    probe_pairs.sort()

    def make_pair_pack(plist: list[tuple[int, int]]):
        q1s = [p[0] for p in plist]
        q2s = [p[1] for p in plist]
        vi1 = torch.tensor([img_idx[int(q_by_id[q]["image_id"])] for q in q1s], dtype=torch.long, device=device)
        qi1 = torch.tensor([q_idx[norm_q(q_by_id[q]["question"])] for q in q1s], dtype=torch.long, device=device)
        vi2 = torch.tensor([img_idx[int(q_by_id[q]["image_id"])] for q in q2s], dtype=torch.long, device=device)
        qi2 = torch.tensor([q_idx[norm_q(q_by_id[q]["question"])] for q in q2s], dtype=torch.long, device=device)
        y1_w = [modal[q] for q in q1s]
        y2_w = [modal[q] for q in q2s]
        y1_i = np.array([v2i.get(w, -1) for w in y1_w], dtype=np.int64)
        y2_i = np.array([v2i.get(w, -1) for w in y2_w], dtype=np.int64)
        is_yn = np.array([a_by_id[p[0]]["answer_type"] == "yes/no" and a_by_id[p[1]]["answer_type"] == "yes/no" and {y1_w[i], y2_w[i]} == {"yes", "no"} for i, p in enumerate(plist)], dtype=bool)
        is_num = np.array([a_by_id[p[0]]["answer_type"] == "number" and a_by_id[p[1]]["answer_type"] == "number" for p in plist], dtype=bool)
        is_oth = (~is_yn) & (~is_num)
        is_rep = np.array([norm_q(q_by_id[p[0]]["question"]) in bg_q_set for p in plist], dtype=bool)
        return {
            "plist": plist, "q1s": q1s, "q2s": q2s,
            "vi1": vi1, "qi1": qi1, "vi2": vi2, "qi2": qi2,
            "y1_w": y1_w, "y2_w": y2_w, "y1_i": y1_i, "y2_i": y2_i,
            "y1_it": torch.from_numpy(np.maximum(y1_i, 0)).to(device),
            "y2_it": torch.from_numpy(np.maximum(y2_i, 0)).to(device),
            "both_inv": (y1_i >= 0) & (y2_i >= 0),
            "is_yn": is_yn, "is_num": is_num, "is_oth": is_oth, "is_rep": is_rep,
        }

    probe_pack = make_pair_pack(probe_pairs)
    probe_y1_t = build_targets_tensor(probe_pack["q1s"])
    probe_y2_t = build_targets_tensor(probe_pack["q2s"])

    bg_vi_all = np.array([img_idx[int(q_by_id[q]["image_id"])] for q in bg_qids], dtype=np.int64)
    bg_qi_all = np.array([q_idx[norm_q(q_by_id[q]["question"])] for q in bg_qids], dtype=np.int64)

    # Precompute sparse target lookup for fast exact bg target construction
    bg_main_idx = sub_data["bg_schedules"][str(sd)]["bg_main_64"]
    bg_extra_idx = sub_data["bg_schedules"][str(sd)]["bg_extra_64"]
    needed_bg = sorted({int(x) for row in bg_main_idx for x in row} | {int(x) for row in bg_extra_idx for x in row})
    bg_sparse = {}
    for bi in needed_bg:
        qid = bg_qids[bi]
        bg_sparse[bi] = [(v2i[ans], soft_target_val(cnt)) for ans, cnt in ans_cnts[qid].items() if ans in v2i]

    def build_bg_targets(bi_arr: np.ndarray) -> torch.Tensor:
        y = np.zeros((len(bi_arr), n_cls), dtype=np.float32)
        for i, bi in enumerate(bi_arr):
            for ci, val in bg_sparse[int(bi)]:
                y[i, ci] = val
        return torch.from_numpy(y).to(device)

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
        bc = ev["both_c"][mask]
        bb = base_both[mask]
        gained = bc & ~bb
        lost = ~bc & bb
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
            rb = replay_both[mask]
            rg = rb & ~bb
            rl = ~rb & bb
            d["pair_gain_minus_replay128"] = float(bc.mean() - rb.mean())
            d["gained_both_vs_r128"] = int((gained & rg).sum())
            d["gained_excl_arm_vs_r128"] = int((gained & ~rg).sum())
            d["gained_excl_r128"] = int((~gained & rg).sum())
            d["lost_both_vs_r128"] = int((lost & rl).sum())
            d["lost_excl_arm_vs_r128"] = int((lost & ~rl).sum())
            d["lost_excl_r128"] = int((~lost & rl).sum())
        return d

    base_sd = torch.load(os.path.join(CKPT_1B, f"MUL__s{sd}__ep10.pt"), map_location="cpu")["state_dict"]
    m0 = MULHead(n_cls).to(device)
    m0.load_state_dict(base_sd)
    m0.eval()
    theta0 = flat_params(m0).clone()
    ev0_p = eval_pack(m0, probe_pack, probe_y1_t, probe_y2_t)
    base_p_both = ev0_p["both_c"]

    yn_m = probe_pack["is_yn"]
    num_m = probe_pack["is_num"]
    oth_m = probe_pack["is_oth"]
    yn_rep_m = yn_m & probe_pack["is_rep"]
    yn_uns_m = yn_m & ~probe_pack["is_rep"]
    all_m = np.ones(len(probe_pairs), dtype=bool)
    masks = [("p_yn", yn_m), ("p_all", all_m), ("p_yn_rep", yn_rep_m), ("p_yn_uns", yn_uns_m), ("p_num", num_m), ("p_oth", oth_m)]

    # First evaluate reused A4-1C REPLAY128 checkpoints to get exact per-step reference masks!
    replay128_preds = {}
    all_rows = []
    diag_rows = []
    pred_store_keys = []
    pred_store_arrs = []

    def compute_diag(model, opt, up: int, rid: str, arm: str, bg_reg: str, obj: str, alpha: float, dr: int, reused: bool, sel_pack, sel_y1_t, sel_y2_t, pair_ord):
        model.eval()
        disp = float(torch.linalg.vector_norm(flat_params(model) - theta0).item())
        bi_main = np.array(bg_main_idx[up], dtype=np.int64)
        if bg_reg == "BG128":
            bi_all = np.concatenate([bi_main, np.array(bg_extra_idx[up], dtype=np.int64)])
        else:
            bi_all = bi_main
        vb = V_t[torch.from_numpy(bg_vi_all[bi_all]).to(device)]
        qb = Q_t[torch.from_numpy(bg_qi_all[bi_all]).to(device)]
        yb = build_bg_targets(bi_all)

        opt.zero_grad(set_to_none=True)
        loss_bg = F.binary_cross_entropy_with_logits(model(vb, qb), yb, reduction="none").sum(-1).mean()
        loss_bg.backward()
        g_bg = flat_grad(model)
        g_bg_norm = float(torch.linalg.vector_norm(g_bg).item())
        opt.zero_grad(set_to_none=True)

        if sel_pack is not None:
            pidx = np.array(pair_ord[up * BATCH_PAIRS:(up + 1) * BATCH_PAIRS], dtype=np.int64)
            pidx_t = torch.from_numpy(pidx).to(device)
            loss_corr = compute_corr_loss(model, V_t, Q_t, sel_pack, pidx_t, sel_y1_t, sel_y2_t, obj)
            loss_corr.backward()
            g_corr = flat_grad(model)
            g_corr_norm = float(torch.linalg.vector_norm(g_corr).item())
            opt.zero_grad(set_to_none=True)
            denom = g_bg_norm * g_corr_norm
            g_cos = float(torch.dot(g_bg, g_corr).item() / denom) if denom > 0 else 0.0
            w_ratio = float((alpha * g_corr_norm) / ((1.0 - alpha) * g_bg_norm)) if g_bg_norm > 0 else 0.0
            lc_val = float(loss_corr.item())
        else:
            g_corr_norm = ""
            g_cos = ""
            w_ratio = ""
            lc_val = ""

        diag_rows.append({
            "run_id": rid, "arm": arm, "bg_regime": bg_reg, "objective": obj, "alpha": alpha,
            "seed": sd, "draw": dr, "update": up, "reused_a41c": int(reused),
            "loss_bg": float(loss_bg.item()), "loss_corr": lc_val,
            "grad_bg_norm": g_bg_norm, "grad_corr_norm": g_corr_norm,
            "grad_cos": g_cos, "weighted_norm_ratio": w_ratio, "param_disp_l2": disp,
        })

    def append_eval_row(rid, arm, bg_reg, obj, alpha, dr, up, reused, ep, sel_pack, sel_ev, ev0_s):
        bg_ep_seen = (128 if bg_reg == "BG128" else 64) * up
        corr_pairs_seen = (0 if sel_pack is None else BATCH_PAIRS) * up
        row = {
            "run_id": rid, "arm": arm, "bg_regime": bg_reg, "objective": obj, "alpha": alpha,
            "seed": sd, "draw": dr, "update": up, "reused_a41c": int(reused),
            "bg_endpoints_seen": bg_ep_seen, "corr_pairs_seen": corr_pairs_seen,
            "total_endpoints_seen": bg_ep_seen + 2 * corr_pairs_seen,
        }
        rb = replay128_preds[up]
        for pref, m in masks:
            d = summarize_mask(ep, m, base_p_both, rb)
            for k, v in d.items():
                row[f"{pref}_{k}"] = v
        if sel_pack is not None:
            ss = summarize_mask(sel_ev, np.ones(len(sel_pack["plist"]), dtype=bool), ev0_s["both_c"], None)
            for k, v in ss.items():
                row[f"sel_{k}"] = v
        else:
            for k in ("n", "pair_acc", "pair_gain", "vqa", "bidir_acc", "bce", "R_mean", "absB_mean", "n_gained", "n_lost", "mastered_ret", "failure_repair_rate"):
                row[f"sel_{k}"] = ""
        all_rows.append(row)
        pred_store_keys.append(f"{rid}__u{up}")
        pred_store_arrs.append(ep["both_c"].astype(np.bool_))

    # 1. Reused A4-1C REPLAY128
    rid_r128 = f"REPLAY128__BG128__NONE__a0.00__s{sd}__d0"
    for up in SAVE_UPDATES:
        ck = torch.load(os.path.join(CKPT_1C, f"REPLAY__s{sd}__d0__u{up}.pt"), map_location="cpu")
        m_r = MULHead(n_cls).to(device); m_r.load_state_dict(ck["state_dict"]); m_r.eval()
        ep = eval_pack(m_r, probe_pack, probe_y1_t, probe_y2_t)
        replay128_preds[up] = ep["both_c"].copy()
        if up in DIAG_UPDATES:
            compute_diag(m_r, torch.optim.AdamW(m_r.parameters(), lr=1e-4, weight_decay=1e-4), up, rid_r128, "REPLAY128", "BG128", "NONE", 0.0, 0, True, None, None, None, None)
        append_eval_row(rid_r128, "REPLAY128", "BG128", "NONE", 0.0, 0, up, True, ep, None, None, None)

    # 2. Prebuild subset packs for this seed
    sub_cache = {}
    for arm, drs in SUB_ARMS:
        for dr in drs:
            sel_pairs = [(int(p[0]), int(p[1])) for p in sub_data["subsets"][str(sd)][f"d{dr}"][arm]]
            sp = make_pair_pack(sel_pairs)
            sy1 = build_targets_tensor(sp["q1s"])
            sy2 = build_targets_tensor(sp["q2s"])
            po = sub_data["pair_orders"][str(sd)][f"d{dr}"]
            ev0_s = eval_pack(m0, sp, sy1, sy2)
            sub_cache[(arm, dr)] = (sp, sy1, sy2, po, ev0_s)

    # 3. Reused A4-1C BG64/FULL/0.50 (10 runs)
    for arm, drs in SUB_ARMS:
        for dr in drs:
            sp, sy1, sy2, po, ev0_s = sub_cache[(arm, dr)]
            rid = f"{arm}__BG64__FULL__a0.50__s{sd}__d{dr}"
            for up in SAVE_UPDATES:
                ck = torch.load(os.path.join(CKPT_1C, f"{arm}__s{sd}__d{dr}__u{up}.pt"), map_location="cpu")
                m_c = MULHead(n_cls).to(device); m_c.load_state_dict(ck["state_dict"]); m_c.eval()
                if up in DIAG_UPDATES:
                    compute_diag(m_c, torch.optim.AdamW(m_c.parameters(), lr=1e-4, weight_decay=1e-4), up, rid, arm, "BG64", "FULL", 0.50, dr, True, sp, sy1, sy2, po)
                ep = eval_pack(m_c, probe_pack, probe_y1_t, probe_y2_t)
                es = eval_pack(m_c, sp, sy1, sy2)
                append_eval_row(rid, arm, "BG64", "FULL", 0.50, dr, up, True, ep, sp, es, ev0_s)

    # 4. New REPLAY64 control (1 run)
    n_new_runs = 0
    n_new_ckpts = 0
    rid_r64 = f"REPLAY64__BG64__NONE__a0.00__s{sd}__d0"
    model = MULHead(n_cls).to(device); model.load_state_dict(base_sd)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    def save_and_eval_new(up, rid, arm, bg_reg, obj, alpha, dr, sel_pack, sel_y1_t, sel_y2_t, ev0_s):
        nonlocal n_new_ckpts
        model.eval()
        torch.save({
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "run_id": rid, "arm": arm, "bg_regime": bg_reg, "objective": obj, "alpha": alpha,
            "seed": sd, "draw": dr, "update": up,
        }, os.path.join(ckpt_out_dir, f"{rid}__u{up}.pt"))
        n_new_ckpts += 1
        ep = eval_pack(model, probe_pack, probe_y1_t, probe_y2_t)
        es = eval_pack(model, sel_pack, sel_y1_t, sel_y2_t) if sel_pack is not None else None
        append_eval_row(rid, arm, bg_reg, obj, alpha, dr, up, False, ep, sel_pack, es, ev0_s)

    compute_diag(model, opt, 0, rid_r64, "REPLAY64", "BG64", "NONE", 0.0, 0, False, None, None, None, None)
    save_and_eval_new(0, rid_r64, "REPLAY64", "BG64", "NONE", 0.0, 0, None, None, None, None)
    for up in range(1, UPDATES + 1):
        model.train()
        bi_main = np.array(bg_main_idx[up - 1], dtype=np.int64)
        vb = V_t[torch.from_numpy(bg_vi_all[bi_main]).to(device)]
        qb = Q_t[torch.from_numpy(bg_qi_all[bi_main]).to(device)]
        yb = build_bg_targets(bi_main)
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(vb, qb), yb, reduction="none").sum(-1).mean()
        loss.backward()
        opt.step()
        if up in DIAG_UPDATES:
            compute_diag(model, opt, up, rid_r64, "REPLAY64", "BG64", "NONE", 0.0, 0, False, None, None, None, None)
        if up in SAVE_UPDATES:
            save_and_eval_new(up, rid_r64, "REPLAY64", "BG64", "NONE", 0.0, 0, None, None, None, None)
    n_new_runs += 1

    # 5. New 90 BG128 corrective runs
    for obj in OBJECTIVES:
        for alpha in ALPHAS:
            for arm, drs in SUB_ARMS:
                for dr in drs:
                    sp, sy1, sy2, po, ev0_s = sub_cache[(arm, dr)]
                    rid = f"{arm}__BG128__{obj}__a{alpha:.2f}__s{sd}__d{dr}"
                    model = MULHead(n_cls).to(device); model.load_state_dict(base_sd)
                    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
                    compute_diag(model, opt, 0, rid, arm, "BG128", obj, alpha, dr, False, sp, sy1, sy2, po)
                    save_and_eval_new(0, rid, arm, "BG128", obj, alpha, dr, sp, sy1, sy2, ev0_s)
                    for up in range(1, UPDATES + 1):
                        model.train()
                        bi_main = np.array(bg_main_idx[up - 1], dtype=np.int64)
                        bi_ex = np.array(bg_extra_idx[up - 1], dtype=np.int64)
                        bi_all = np.concatenate([bi_main, bi_ex])
                        pidx = np.array(po[(up - 1) * BATCH_PAIRS:up * BATCH_PAIRS], dtype=np.int64)
                        pidx_t = torch.from_numpy(pidx).to(device)
                        vb = V_t[torch.from_numpy(bg_vi_all[bi_all]).to(device)]
                        qb = Q_t[torch.from_numpy(bg_qi_all[bi_all]).to(device)]
                        yb = build_bg_targets(bi_all)
                        opt.zero_grad(set_to_none=True)
                        lb = F.binary_cross_entropy_with_logits(model(vb, qb), yb, reduction="none").sum(-1).mean()
                        lc = compute_corr_loss(model, V_t, Q_t, sp, pidx_t, sy1, sy2, obj)
                        loss = (1.0 - alpha) * lb + alpha * lc
                        loss.backward()
                        opt.step()
                        if up in DIAG_UPDATES:
                            compute_diag(model, opt, up, rid, arm, "BG128", obj, alpha, dr, False, sp, sy1, sy2, po)
                        if up in SAVE_UPDATES:
                            save_and_eval_new(up, rid, arm, "BG128", obj, alpha, dr, sp, sy1, sy2, ev0_s)
                    n_new_runs += 1
            print(f"[s{sd}] Finished BG128/{obj}/a{alpha:.2f} (cum new_runs={n_new_runs})", flush=True)

    # Save shard CSVs, probe prediction masks, and receipt
    with open(os.path.join(shard_dir, f"shard_s{sd}_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
    with open(os.path.join(shard_dir, f"shard_s{sd}_diagnostics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys())); w.writeheader(); w.writerows(diag_rows)
    np.savez_compressed(
        os.path.join(shard_dir, f"shard_s{sd}_probe_preds_private.npz"),
        keys=np.array(pred_store_keys),
        preds=np.stack(pred_store_arrs, axis=0),
        base_both=base_p_both.astype(np.bool_),
        is_yn=yn_m, is_num=num_m, is_oth=oth_m, is_rep=probe_pack["is_rep"],
    )
    rcpt = {
        "schema_version": "paper_a_a4_1d_shard_run_receipt_v1",
        "stage": "A4-1D",
        "seed": sd,
        "status": "A4_1D_SHARD_RUN_COMPLETE",
        "generated_by": "acmmm/paper_a/a4_1d_train_and_eval.py",
        "script_sha256": sha256_file(__file__),
        "subsets_and_schedules_sha256": sub_sha,
        "development_role_status": "UNOPENED_SEALED",
        "n_new_runs": n_new_runs,
        "n_new_checkpoints": n_new_ckpts,
        "n_total_rows": len(all_rows),
        "n_diag_rows": len(diag_rows),
        "n_probe_pairs": len(probe_pairs),
        "n_probe_yn": int(yn_m.sum()),
        "n_probe_num": int(num_m.sum()),
        "n_probe_oth": int(oth_m.sum()),
        "elapsed_s": round(time.time() - t0, 2),
    }
    json.dump(rcpt, open(os.path.join(shard_dir, f"shard_s{sd}_run_receipt.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A4-1D SHARD s{sd}: new_runs={n_new_runs}, new_ckpts={n_new_ckpts}, total_rows={len(all_rows)}, elapsed={rcpt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
