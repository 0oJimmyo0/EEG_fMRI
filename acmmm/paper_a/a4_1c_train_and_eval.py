"""A4-1C Tasks 4 & 5 — Corrective acquisition vs transfer experiment (85 runs x 6 updates = 510 ckpts).

Reset from identical per-seed A4-1B MUL epoch-10 weights. Fresh AdamW(lr=1e-4, wd=1e-4), FP32.
160 updates, save [0,10,20,40,80,160], primary u80.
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
CKPT_IN_DIR = os.path.join(A41B, "checkpoints")
A41C = os.path.join(DATA, "paper_a-a4_1c")
CKPT_OUT_DIR = os.path.join(A41C, "checkpoints")

SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = [0, 1, 2]
DET_ARMS = ["REPLAY", "Y-LOSS"]
STOCH_ARMS = ["Y-RANDOM", "Y-OVERRIDE", "Y-REVERSE", "Y-MATCH-O", "Y-MATCH-R"]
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


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(CKPT_OUT_DIR, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    sub_data = json.load(open(os.path.join(A41C, "a4_1c_subsets_and_schedules_private.json")))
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

    # Precompute target helper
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
        is_rep = np.array([norm_q(q_by_id[p[0]]["question"]) in bg_q_set for p in plist], dtype=bool)
        return {"plist": plist, "q1s": q1s, "q2s": q2s, "vi1": vi1, "qi1": qi1, "vi2": vi2, "qi2": qi2, "y1_w": y1_w, "y2_w": y2_w, "y1_i": y1_i, "y2_i": y2_i, "both_inv": (y1_i >= 0) & (y2_i >= 0), "is_yn": is_yn, "is_rep": is_rep}

    probe_pack = make_pair_pack(probe_pairs)
    probe_y1_t = build_targets_tensor(probe_pack["q1s"])
    probe_y2_t = build_targets_tensor(probe_pack["q2s"])

    bg_vi_all = np.array([img_idx[int(q_by_id[q]["image_id"])] for q in bg_qids], dtype=np.int64)
    bg_qi_all = np.array([q_idx[norm_q(q_by_id[q]["question"])] for q in bg_qids], dtype=np.int64)

    @torch.no_grad()
    def eval_pack(model, pack, yt1=None, yt2=None):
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
            if yt1 is not None:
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
                    rv, bv = 0.5 * (d1 - d2), 0.5 * (d1 + d2)
                    R_arr[idx_p] = rv
                    absB_arr[idx_p] = abs(bv)
                    bidir_ok[idx_p] = (d1 > TIE_TOL) and (-d2 > TIE_TOL)
        return {"both_c": both_c, "vqa_p": vqa_p, "bidir_ok": bidir_ok, "R": R_arr, "absB": absB_arr, "bce": bce_arr}

    def summarize_mask(ev, mask, base_both):
        bc = ev["both_c"][mask]
        bb = base_both[mask]
        return {
            "pair_acc": float(bc.mean()),
            "pair_gain": float(bc.mean() - bb.mean()),
            "vqa": float(ev["vqa_p"][mask].mean()),
            "bidir_acc": float(ev["bidir_ok"][mask].mean()),
            "bce": float(ev["bce"][mask].mean()),
            "R_mean": float(ev["R"][mask].mean()),
            "absB_mean": float(ev["absB"][mask].mean()),
            "n_gained": int((bc & ~bb).sum()),
            "n_lost": int((~bc & bb).sum()),
            "mastered_ret": float(bc[bb].mean()) if bb.any() else 0.0,
        }

    all_rows = []
    n_runs = 0
    n_ckpts = 0
    for sd in SEEDS:
        base_sd = torch.load(os.path.join(CKPT_IN_DIR, f"MUL__s{sd}__ep10.pt"), map_location="cpu")["state_dict"]
        bg_main_idx = sub_data["bg_schedules"][str(sd)]["bg_main_64"]
        bg_extra_idx = sub_data["bg_schedules"][str(sd)]["bg_extra_64"]
        # Prebuild per-seed baseline probe metrics (u0)
        m0 = MULHead(n_cls).to(device); m0.load_state_dict(base_sd); m0.eval()
        ev0_p = eval_pack(m0, probe_pack, probe_y1_t, probe_y2_t)
        base_p_both = ev0_p["both_c"]
        yn_m = probe_pack["is_yn"]
        yn_rep_m = yn_m & probe_pack["is_rep"]
        yn_uns_m = yn_m & ~probe_pack["is_rep"]
        all_m = np.ones(len(probe_pairs), dtype=bool)

        # Build run list: 2 deterministic + 5*3 stochastic = 17 runs/seed
        runs = [(arm, 0) for arm in DET_ARMS] + [(arm, dr) for arm in STOCH_ARMS for dr in DRAWS]
        for arm, dr in runs:
            rid = f"{arm}__s{sd}__d{dr}"
            model = MULHead(n_cls).to(device)
            model.load_state_dict(base_sd)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

            if arm != "REPLAY":
                sel_pairs = [(int(p[0]), int(p[1])) for p in sub_data["subsets"][str(sd)][f"d{dr}"][arm]]
                sel_pack = make_pair_pack(sel_pairs)
                sel_y1_t = build_targets_tensor(sel_pack["q1s"])
                sel_y2_t = build_targets_tensor(sel_pack["q2s"])
                pair_ord = sub_data["pair_orders"][str(sd)][f"d{dr}"]
                ev0_s = eval_pack(model, sel_pack, sel_y1_t, sel_y2_t)
                sel_all_m = np.ones(len(sel_pairs), dtype=bool)
            else:
                sel_pack = None

            def record_step(up: int):
                nonlocal n_ckpts
                model.eval()
                torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "arm": arm, "seed": sd, "draw": dr, "update": up}, os.path.join(CKPT_OUT_DIR, f"{rid}__u{up}.pt"))
                n_ckpts += 1
                ep = eval_pack(model, probe_pack, probe_y1_t, probe_y2_t)
                s_yn = summarize_mask(ep, yn_m, base_p_both)
                s_all = summarize_mask(ep, all_m, base_p_both)
                s_rep = summarize_mask(ep, yn_rep_m, base_p_both)
                s_uns = summarize_mask(ep, yn_uns_m, base_p_both)
                row = {"arm": arm, "seed": sd, "draw": dr, "update": up}
                for pref, d in (("p_yn", s_yn), ("p_all", s_all), ("p_yn_rep", s_rep), ("p_yn_uns", s_uns)):
                    for k, v in d.items():
                        row[f"{pref}_{k}"] = v
                if sel_pack is not None:
                    es = eval_pack(model, sel_pack, sel_y1_t, sel_y2_t)
                    ss = summarize_mask(es, sel_all_m, ev0_s["both_c"])
                    for k, v in ss.items():
                        row[f"sel_{k}"] = v
                else:
                    for k in ("pair_acc", "pair_gain", "vqa", "bidir_acc", "bce", "R_mean", "absB_mean", "n_gained", "n_lost", "mastered_ret"):
                        row[f"sel_{k}"] = ""
                all_rows.append(row)

            record_step(0)
            for up in range(1, UPDATES + 1):
                model.train()
                bi_main = np.array(bg_main_idx[up - 1], dtype=np.int64)
                bg_q_b = [bg_qids[int(x)] for x in bi_main]
                if arm == "REPLAY":
                    bi_ex = np.array(bg_extra_idx[up - 1], dtype=np.int64)
                    bi_all = np.concatenate([bi_main, bi_ex])
                    bg_q_all = bg_q_b + [bg_qids[int(x)] for x in bi_ex]
                    vb = V_t[torch.from_numpy(bg_vi_all[bi_all]).to(device)]
                    qb = Q_t[torch.from_numpy(bg_qi_all[bi_all]).to(device)]
                    yb = build_targets_tensor(bg_q_all)
                    opt.zero_grad(set_to_none=True)
                    loss = F.binary_cross_entropy_with_logits(model(vb, qb), yb, reduction="none").sum(-1).mean()
                    loss.backward()
                    opt.step()
                else:
                    pidx = np.array(pair_ord[(up - 1) * BATCH_PAIRS: up * BATCH_PAIRS], dtype=np.int64)
                    pidx_t = torch.from_numpy(pidx).to(device)
                    vc = torch.cat([V_t[sel_pack["vi1"][pidx_t]], V_t[sel_pack["vi2"][pidx_t]]], dim=0)
                    qc = torch.cat([Q_t[sel_pack["qi1"][pidx_t]], Q_t[sel_pack["qi2"][pidx_t]]], dim=0)
                    yc = torch.cat([sel_y1_t[pidx_t], sel_y2_t[pidx_t]], dim=0)
                    vb = V_t[torch.from_numpy(bg_vi_all[bi_main]).to(device)]
                    qb = Q_t[torch.from_numpy(bg_qi_all[bi_main]).to(device)]
                    yb = build_targets_tensor(bg_q_b)
                    opt.zero_grad(set_to_none=True)
                    lc = F.binary_cross_entropy_with_logits(model(vc, qc), yc, reduction="none").sum(-1).mean()
                    lb = F.binary_cross_entropy_with_logits(model(vb, qb), yb, reduction="none").sum(-1).mean()
                    loss = 0.5 * lc + 0.5 * lb
                    loss.backward()
                    opt.step()
                if up in SAVE_UPDATES:
                    record_step(up)
            n_runs += 1
        print(f"Completed seed {sd} (17 runs, 102 ckpts)", flush=True)

    with open(os.path.join(P, "A4_1C_RESULTS_ALL_510.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)

    # Compact u80 summary (average draws within seed first, then across 5 seeds!)
    u80_arms = {}
    for arm in DET_ARMS + STOCH_ARMS:
        per_seed = []
        for sd in SEEDS:
            sub = [r for r in all_rows if r["arm"] == arm and r["seed"] == sd and r["update"] == 80]
            per_seed.append({k: float(np.mean([float(r[k]) for r in sub])) for k in ("p_yn_pair_acc", "p_yn_pair_gain", "p_yn_vqa", "p_yn_bidir_acc", "p_yn_bce", "p_yn_R_mean", "p_yn_absB_mean", "p_yn_mastered_ret", "p_all_pair_acc", "p_all_pair_gain", "p_all_vqa", "p_yn_rep_pair_gain", "p_yn_uns_pair_gain")})
            if arm != "REPLAY":
                per_seed[-1]["sel_pair_acc"] = float(np.mean([float(r["sel_pair_acc"]) for r in sub]))
                per_seed[-1]["sel_pair_gain"] = float(np.mean([float(r["sel_pair_gain"]) for r in sub]))
                per_seed[-1]["sel_R_mean"] = float(np.mean([float(r["sel_R_mean"]) for r in sub]))
        u80_arms[arm] = {k: float(np.mean([d[k] for d in per_seed])) for k in per_seed[0]}
        u80_arms[arm]["p_yn_pair_gain_per_seed"] = [round(d["p_yn_pair_gain"], 6) for d in per_seed]

    # Primary descriptive contrast: Y-MATCH-O minus Y-MATCH-R yes/no probe pair gain at u80 (within seed)
    prim_per_seed = []
    for sd in SEEDS:
        mo = float(np.mean([float(r["p_yn_pair_gain"]) for r in all_rows if r["arm"] == "Y-MATCH-O" and r["seed"] == sd and r["update"] == 80]))
        mr = float(np.mean([float(r["p_yn_pair_gain"]) for r in all_rows if r["arm"] == "Y-MATCH-R" and r["seed"] == sd and r["update"] == 80]))
        prim_per_seed.append(mo - mr)

    # Replay-adjusted gains
    for arm in DET_ARMS + STOCH_ARMS:
        u80_arms[arm]["p_yn_pair_gain_minus_replay"] = u80_arms[arm]["p_yn_pair_gain"] - u80_arms["REPLAY"]["p_yn_pair_gain"]

    rcpt = {
        "schema_version": "paper_a_a4_1c_run_receipt_v1",
        "status": "A4_1C_RUN_COMPLETE",
        "date": "2026-12-31",
        "generated_by": "acmmm/paper_a/a4_1c_train_and_eval.py",
        "script_sha256": sha256_file(__file__),
        "elapsed_s": round(time.time() - t0, 2),
        "n_runs": n_runs,
        "n_checkpoints": n_ckpts,
        "development_role_status": "UNOPENED_SEALED",
        "u80_summary": u80_arms,
        "primary_contrast_match_o_minus_r_u80_yn_pair_gain": {
            "per_seed": [round(x, 6) for x in prim_per_seed],
            "mean": float(np.mean(prim_per_seed)),
            "min": float(np.min(prim_per_seed)),
            "max": float(np.max(prim_per_seed)),
            "n_positive_seeds": int(sum(x > 0 for x in prim_per_seed)),
        },
    }
    json.dump(rcpt, open(os.path.join(R, "A4_1C_RUN_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A4-1C RUN: runs={n_runs}, ckpts={n_ckpts}, primary_O-R={rcpt['primary_contrast_match_o_minus_r_u80_yn_pair_gain']['mean']:+.5f}, elapsed={rcpt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
