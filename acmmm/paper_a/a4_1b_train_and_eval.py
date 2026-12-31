"""A4-1B Tasks 2 & 3 — Frozen CLIP VQA heads (QONLY/IONLY/ADD/MUL), background-only training.

Evaluates background, candidate, and diagnostic probe ONLY. Development stays UNOPENED.
4 heads x 5 seeds = 20 runs, checkpoints [1,2,4,6,8,10] = 120 checkpoints.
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
CKPT_DIR = os.path.join(A41B, "checkpoints")

SEEDS = [42, 1027, 3407, 67, 666]
HEADS = ["QONLY", "IONLY", "ADD", "MUL"]
EPOCHS = 10
CKPT_EPOCHS = [1, 2, 4, 6, 8, 10]
BATCH = 256
VOCAB_K = 3000

CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've", "couldnt": "couldn't",
    "didnt": "didn't", "doesnt": "doesn't", "dont": "don't", "hadnt": "hadn't", "hasnt": "hasn't",
    "havent": "haven't", "hes": "he's", "isnt": "isn't", "itll": "it'll", "let's": "let's",
    "mightnt": "mightn't", "mustnt": "mustn't", "neednt": "needn't", "oclock": "o'clock", "shant": "shan't",
    "she's": "she's", "shouldnt": "shouldn't", "thats": "that's", "theres": "there's", "theyre": "they're",
    "theyve": "they've", "wasnt": "wasn't", "weve": "we've", "werent": "weren't", "whats": "what's",
    "whos": "who's", "wont": "won't", "wouldnt": "wouldn't", "youre": "you're", "youve": "you've",
}
MANUAL_MAP = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
ARTICLES = {"a", "an", "the"}
PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
COMMA_STRIP = re.compile(r"(\d)(\,)(\d)")
PUNCT = [";", r"/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-", ">", "<", "@", "`", ",", "?", "!"]


def norm_ans(ans: str) -> str:
    s = ans.replace("\n", " ").replace("\t", " ").strip().lower()
    s = COMMA_STRIP.sub(r"\1\3", s)
    for p in PUNCT:
        s = s.replace(p, "" if ((p + " " in s or " " + p in s) or re.search(COMMA_STRIP, s)) else " ")
    s = PERIOD_STRIP.sub("", s)
    return " ".join(CONTRACTIONS.get(MANUAL_MAP.get(w, w), MANUAL_MAP.get(w, w)) for w in s.split() if MANUAL_MAP.get(w, w) not in ARTICLES)


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower().rstrip("?.!")).strip()


def soft_target_val(c: int) -> float:
    return min(1.0, c * 0.3) if c < 4 else 1.0


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


class VQAHead(nn.Module):
    def __init__(self, mode: str, n_cls: int = VOCAB_K):
        super().__init__()
        self.mode = mode
        self.pv = nn.Linear(512, 512)
        self.lnv = nn.LayerNorm(512)
        self.pq = nn.Linear(512, 512)
        self.lnq = nn.LayerNorm(512)
        in_d = 512 if mode in ("QONLY", "IONLY") else (1024 if mode == "ADD" else 1536)
        self.cls = nn.Linear(in_d, n_cls)

    def forward(self, v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        hv = F.gelu(self.lnv(self.pv(v)))
        hq = F.gelu(self.lnq(self.pq(q)))
        if self.mode == "QONLY": z = hq
        elif self.mode == "IONLY": z = hv
        elif self.mode == "ADD": z = torch.cat([hv, hq], dim=-1)
        elif self.mode == "MUL": z = torch.cat([hv, hq, hv * hq], dim=-1)
        else: raise ValueError(self.mode)
        return self.cls(z)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    # Load frozen CLIP caches
    v_npz = np.load(os.path.join(A41B, "clip_vitb16_images_fp16_private.npz"), allow_pickle=False)
    img_ids = v_npz["image_ids"]
    img_idx = {int(iid): i for i, iid in enumerate(img_ids)}
    V_all = v_npz["embeddings"].astype(np.float32)
    q_list = json.load(open(os.path.join(A41B, "clip_norm_questions_index_private.json")))
    q_idx = {s: i for i, s in enumerate(q_list)}
    Q_all = np.load(os.path.join(A41B, "clip_vitb16_q_embs_fp16_private.npy")).astype(np.float32)

    ir = {int(k): v for k, v in json.load(open(A41A_MAN))["B40"].items()}
    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Questions_Train_mscoco.zip")) as zf:
        qs = json.loads(zf.read("v2_OpenEnded_mscoco_train2014_questions.json"))["questions"]
    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Annotations_Train_mscoco.zip")) as zf:
        anns = json.loads(zf.read("v2_mscoco_train2014_annotations.json"))["annotations"]
    with zipfile.ZipFile(os.path.join(A40_RAW, "v2_Complementary_Pairs_Train_mscoco.zip")) as zf:
        pairs = json.loads(zf.read("v2_mscoco_train2014_complementary_pairs.json"))

    q_by_id = {int(q["question_id"]): q for q in qs}
    a_by_id = {int(a["question_id"]): a for a in anns}
    nc = {}
    ans_cnts_by_q = {}
    modal_ans, modal_cnt, uniq_mod = {}, {}, {}
    for qid, a in a_by_id.items():
        cnts = collections.Counter()
        for x in a["answers"]:
            ra = x["answer"]
            if ra not in nc: nc[ra] = norm_ans(ra)
            cnts[nc[ra]] += 1
        ans_cnts_by_q[qid] = cnts
        t2 = cnts.most_common(2)
        modal_ans[qid], modal_cnt[qid] = t2[0][0], t2[0][1]
        uniq_mod[qid] = (len(t2) == 1 or t2[0][1] > t2[1][1])

    # Background ONLY vocabulary (freq desc, lexical tie-break)
    bg_qids = sorted(qid for qid, q in q_by_id.items() if ir[int(q["image_id"])] == "background")
    bg_modal_freq = collections.Counter(modal_ans[qid] for qid in bg_qids)
    vocab = [w for w, _ in sorted(bg_modal_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:VOCAB_K]]
    v2i = {w: i for i, w in enumerate(vocab)}
    vocab_path = os.path.join(A41B, "b40_s42_bg_vocab3000_private.json")
    json.dump(vocab, open(vocab_path, "w"))

    # Precompute sparse target lists for background training (memory efficient!)
    bg_vi = np.array([img_idx[int(q_by_id[qid]["image_id"])] for qid in bg_qids], dtype=np.int64)
    bg_qi = np.array([q_idx[norm_q(q_by_id[qid]["question"])] for qid in bg_qids], dtype=np.int64)
    n_bg = len(bg_qids)
    # Build dense float32 target matrix in RAM: 177K x 3000 x 4 bytes ~ 2.1 GiB (fits easily!)
    Y_bg = np.zeros((n_bg, VOCAB_K), dtype=np.float32)
    n_all_zero = 0
    for i, qid in enumerate(bg_qids):
        hit = False
        for ans, c in ans_cnts_by_q[qid].items():
            ci = v2i.get(ans)
            if ci is not None:
                Y_bg[i, ci] = soft_target_val(c)
                hit = True
        if not hit:
            n_all_zero += 1
    print(f"Background: n={n_bg}, vocab={VOCAB_K}, all_zero_targets={n_all_zero} ({n_all_zero/n_bg:.4f})", flush=True)

    # Eligible complementary pairs for candidate & probe ONLY (dev stays UNOPENED!)
    seen_e, eval_pairs = set(), {"candidate": [], "probe": []}
    for q1, q2 in pairs:
        q1, q2 = int(q1), int(q2)
        ek = (min(q1, q2), max(q1, q2))
        if ek in seen_e: continue
        seen_e.add(ek)
        r1, r2 = ir[int(q_by_id[q1]["image_id"])], ir[int(q_by_id[q2]["image_id"])]
        if r1 != r2 or r1 not in ("candidate", "probe"): continue
        if uniq_mod[q1] and uniq_mod[q2] and modal_cnt[q1] >= 7 and modal_cnt[q2] >= 7 and modal_ans[q1] != modal_ans[q2]:
            eval_pairs[r1].append(ek)
    print(f"Eval pairs (dev UNOPENED): cand={len(eval_pairs['candidate'])}, probe={len(eval_pairs['probe'])}", flush=True)

    V_t = torch.from_numpy(V_all).to(device)
    Q_t = torch.from_numpy(Q_all).to(device)

    def eval_role_pairs(model, role: str) -> dict:
        plist = eval_pairs[role]
        vi1 = np.array([img_idx[int(q_by_id[p[0]]["image_id"])] for p in plist], dtype=np.int64)
        qi1 = np.array([q_idx[norm_q(q_by_id[p[0]]["question"])] for p in plist], dtype=np.int64)
        vi2 = np.array([img_idx[int(q_by_id[p[1]]["image_id"])] for p in plist], dtype=np.int64)
        qi2 = np.array([q_idx[norm_q(q_by_id[p[1]]["question"])] for p in plist], dtype=np.int64)
        y1_w = [modal_ans[p[0]] for p in plist]
        y2_w = [modal_ans[p[1]] for p in plist]
        pred1, pred2 = [], []
        rs = []
        n_both_inv = 0
        with torch.no_grad():
            for i in range(0, len(plist), 512):
                s1 = model(V_t[vi1[i:i+512]], Q_t[qi1[i:i+512]]).cpu().numpy()
                s2 = model(V_t[vi2[i:i+512]], Q_t[qi2[i:i+512]]).cpu().numpy()
                p1 = np.argmax(s1, axis=-1)
                p2 = np.argmax(s2, axis=-1)
                pred1.extend(p1.tolist()); pred2.extend(p2.tolist())
                for j in range(len(p1)):
                    w1, w2 = y1_w[i + j], y2_w[i + j]
                    if w1 in v2i and w2 in v2i:
                        c1, c2 = v2i[w1], v2i[w2]
                        r_val = float(s1[j, c1] - s1[j, c2] + s2[j, c2] - s2[j, c1])
                        rs.append(r_val)
                        n_both_inv += 1
        rs_arr = np.array(rs, dtype=np.float64)
        both_c = one_c = none_c = same_p = 0
        vqa_scores = []
        for idx, (q1, q2) in enumerate(plist):
            pw1, pw2 = vocab[pred1[idx]], vocab[pred2[idx]]
            if pw1 == pw2: same_p += 1
            m1, m2 = (pw1 == y1_w[idx]), (pw2 == y2_w[idx])
            if m1 and m2: both_c += 1
            elif m1 or m2: one_c += 1
            else: none_c += 1
            vqa_scores.append(min(1.0, ans_cnts_by_q[q1].get(pw1, 0) / 3.0))
            vqa_scores.append(min(1.0, ans_cnts_by_q[q2].get(pw2, 0) / 3.0))
        return {
            "n_pairs": len(plist), "n_both_invocab": n_both_inv,
            "vqa_score": float(np.mean(vqa_scores)),
            "both_modal_frac": both_c / len(plist), "one_modal_frac": one_c / len(plist), "neither_modal_frac": none_c / len(plist),
            "same_pred_frac": same_p / len(plist),
            "r_mean": float(np.mean(rs_arr)) if len(rs_arr) else 0.0,
            "r_median": float(np.median(rs_arr)) if len(rs_arr) else 0.0,
            "r_pos_frac": float(np.mean(rs_arr > 0)) if len(rs_arr) else 0.0,
            "r_tie_frac": float(np.mean(rs_arr == 0)) if len(rs_arr) else 0.0,
            "r_neg_frac": float(np.mean(rs_arr < 0)) if len(rs_arr) else 0.0,
        }

    rows = []
    n_ckpts = 0
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        epoch_perms = [rng.permutation(n_bg) for _ in range(EPOCHS)]
        for head in HEADS:
            set_seed(sd)
            model = VQAHead(head, VOCAB_K).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            rid = f"{head}__s{sd}"
            for ep in range(1, EPOCHS + 1):
                model.train()
                perm = epoch_perms[ep - 1]
                ep_loss = 0.0
                n_steps = 0
                for i in range(0, n_bg, BATCH):
                    bi = perm[i:i + BATCH]
                    vb = V_t[bg_vi[bi]]
                    qb = Q_t[bg_qi[bi]]
                    yb = torch.from_numpy(Y_bg[bi]).to(device)
                    opt.zero_grad(set_to_none=True)
                    logits = model(vb, qb)
                    loss = F.binary_cross_entropy_with_logits(logits, yb, reduction="none").sum(dim=-1).mean()
                    loss.backward()
                    opt.step()
                    ep_loss += float(loss.item())
                    n_steps += 1
                if ep not in CKPT_EPOCHS:
                    continue
                model.eval()
                torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "head": head, "seed": sd, "epoch": ep, "vocab_sha256": sha256_file(vocab_path)}, os.path.join(CKPT_DIR, f"{rid}__ep{ep}.pt"))
                n_ckpts += 1
                mc = eval_role_pairs(model, "candidate")
                mp = eval_role_pairs(model, "probe")
                if head == "QONLY":
                    assert abs(mc["r_mean"]) <= 1e-6 and abs(mp["r_mean"]) <= 1e-6, f"QONLY margin nonzero: {mc['r_mean']}, {mp['r_mean']}"
                rows.append({"head": head, "seed": sd, "epoch": ep, "train_bce_loss": ep_loss / n_steps, **{f"cand_{k}": v for k, v in mc.items()}, **{f"probe_{k}": v for k, v in mp.items()}})
                print(f"  [{rid} ep{ep:2d}] loss={ep_loss/n_steps:.3f} cand_vqa={mc['vqa_score']:.4f} r={mc['r_mean']:.3f} both={mc['both_modal_frac']:.3f} probe_vqa={mp['vqa_score']:.4f}", flush=True)

    with open(os.path.join(P, "A4_1B_RESULTS_ALL_120.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # Compact epoch-10 summary + MUL - others contrasts
    e10 = {}
    for h in HEADS:
        sub_r = [r for r in rows if r["head"] == h and r["epoch"] == 10]
        e10[h] = {k: float(np.mean([r[k] for r in sub_r])) for k in ("cand_vqa_score", "cand_both_modal_frac", "cand_one_modal_frac", "cand_neither_modal_frac", "cand_same_pred_frac", "cand_r_mean", "cand_r_pos_frac", "cand_r_tie_frac", "cand_r_neg_frac", "probe_vqa_score", "probe_both_modal_frac", "probe_r_mean")}
    contrasts = {f"MUL_minus_{h}": {k: e10["MUL"][k] - e10[h][k] for k in ("cand_vqa_score", "cand_r_mean", "probe_vqa_score", "probe_r_mean")} for h in ("QONLY", "IONLY", "ADD")}

    rcpt = {
        "schema_version": "paper_a_a4_1b_train_receipt_v1",
        "status": "A4_1B_TRAIN_COMPLETE",
        "date": "2026-12-31",
        "elapsed_s": round(time.time() - t0, 2),
        "n_runs": 20, "n_checkpoints": n_ckpts,
        "n_bg_questions": n_bg, "n_all_zero_targets": n_all_zero,
        "vocab_sha256": sha256_file(vocab_path),
        "development_role_status": "UNOPENED_SEALED",
        "epoch10_summary": e10,
        "epoch10_contrasts": contrasts,
    }
    json.dump(rcpt, open(os.path.join(R, "A4_1B_TRAIN_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A4-1B TRAIN/EVAL: 120 ckpts, elapsed={rcpt['elapsed_s']}s")


if __name__ == "__main__":
    main()
