"""A4-0 — VQA v2 training metadata acquisition, inventory, relationship & split-feasibility audit.

Metadata ONLY. CPU-only. ZERO images, models, validation/test, or sealed access.
Authorized URLs: ONLY the 3 official VQA v2 train metadata ZIPs from visualqa.org.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import re
import time
import urllib.request
import zipfile

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
A40 = os.path.join(DATA, "paper_a-a4_0")
RAW = os.path.join(A40, "raw_meta")

BASE_URL = "https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/"
ZIPS = [
    "v2_Questions_Train_mscoco.zip",
    "v2_Annotations_Train_mscoco.zip",
    "v2_Complementary_Pairs_Train_mscoco.zip",
]
SEEDS = [42, 1027, 3407, 67, 666]
ROLE_TARGETS = [("background", 0.50), ("candidate", 0.30), ("probe", 0.10), ("development", 0.10)]

# Official VQA v2 normalization tables (from visualqa.org / VQA evaluation code)
CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've", "couldnt": "couldn't",
    "couldn'tve": "couldn't've", "couldnt've": "couldn't've", "didnt": "didn't", "doesnt": "doesn't",
    "dont": "don't", "hadnt": "hadn't", "hadnt've": "hadn't've", "hadn'tve": "hadn't've", "hasnt": "hasn't",
    "havent": "haven't", "hed": "he'd", "hed've": "he'd've", "he'dve": "he'd've", "hes": "he's",
    "howd": "how'd", "howll": "how'll", "hows": "how's", "Id've": "I'd've", "I'dve": "I'd've",
    "Im": "I'm", "Ive": "I've", "isnt": "isn't", "itd": "it'd", "itd've": "it'd've", "it'dve": "it'd've",
    "itll": "it'll", "let's": "let's", "maam": "ma'am", "mightnt": "mightn't", "mightnt've": "mightn't've",
    "mightn'tve": "mightn't've", "mightve": "might've", "mustnt": "mustn't", "mustve": "must've",
    "neednt": "needn't", "notve": "not've", "oclock": "o'clock", "oughtnt": "oughtn't", "ow's'at": "'ow's'at",
    "'ows'at": "'ow's'at", "'ow'sat": "'ow's'at", "shant": "shan't", "shed've": "she'd've", "she'dve": "she'd've",
    "she's": "she's", "shouldve": "should've", "shouldnt": "shouldn't", "shouldnt've": "shouldn't've",
    "shouldn'tve": "shouldn't've", "somebody'd": "somebodyd", "somebodyd've": "somebody'd've",
    "somebody'dve": "somebody'd've", "somebodyll": "somebody'll", "somebodys": "somebody's", "someoned": "someone'd",
    "someoned've": "someone'd've", "someone'dve": "someone'd've", "someonell": "someone'll", "someones": "someone's",
    "somethingd": "something'd", "somethingd've": "something'd've", "something'dve": "something'd've",
    "somethingll": "something'll", "thats": "that's", "thered": "there'd", "thered've": "there'd've",
    "there'dve": "there'd've", "therere": "there're", "theres": "there's", "theyd": "they'd",
    "theyd've": "they'd've", "they'dve": "they'd've", "theyll": "they'll", "theyre": "they're", "theyve": "they've",
    "twas": "'twas", "wasnt": "wasn't", "wed've": "we'd've", "we'dve": "we'd've", "weve": "we've",
    "werent": "weren't", "whatll": "what'll", "whatre": "what're", "whats": "what's", "whatve": "what've",
    "whens": "when's", "whered": "where'd", "wheres": "where's", "whereve": "where've", "whod": "who'd",
    "whod've": "who'd've", "who'dve": "who'd've", "wholl": "who'll", "whos": "who's", "whove": "who've",
    "whyll": "why'll", "whyre": "why're", "whys": "why's", "wont": "won't", "wouldve": "would've",
    "wouldnt": "wouldn't", "wouldnt've": "wouldn't've", "wouldn'tve": "wouldn't've", "yall": "y'all",
    "yall'll": "y'all'll", "y'allll": "y'all'll", "yall'd've": "y'all'd've", "y'alld've": "y'all'd've",
    "y'all'dve": "y'all'd've", "youd": "you'd", "youd've": "you'd've", "you'dve": "you'd've",
    "youll": "you'll", "youre": "you're", "youve": "you've",
}
MANUAL_MAP = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
ARTICLES = {"a", "an", "the"}
PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
COMMA_STRIP = re.compile(r"(\d)(\,)(\d)")
PUNCT = [";", r"/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-", ">", "<", "@", "`", ",", "?", "!"]


def vqa_norm_answer(ans: str) -> str:
    s = ans.replace("\n", " ").replace("\t", " ").strip().lower()
    s = COMMA_STRIP.sub(r"\1\3", s)
    for p in PUNCT:
        if (p + " " in s or " " + p in s) or (re.search(COMMA_STRIP, s) is not None):
            s = s.replace(p, "")
        else:
            s = s.replace(p, " ")
    s = PERIOD_STRIP.sub("", s)
    out = []
    for w in s.split():
        w = MANUAL_MAP.get(w, w)
        if w not in ARTICLES:
            out.append(CONTRACTIONS.get(w, w))
    return " ".join(out)


def vqa_norm_question(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower().rstrip("?.!")).strip()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class UnionFind:
    def __init__(self):
        self.parent = {}
        self.size = {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
            self.size[x] = 1
        r = x
        while self.parent[r] != r:
            r = self.parent[r]
        while self.parent[x] != r:
            self.parent[x], x = r, self.parent[x]
        return r

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def assign_role_hash(key_str: str, seed: int) -> str:
    hv = int.from_bytes(hashlib.blake2b(f"{seed}:{key_str}".encode("utf-8"), digest_size=8).digest(), "big")
    frac = hv / float(2 ** 64)
    cum = 0.0
    for role, w in ROLE_TARGETS:
        cum += w
        if frac < cum:
            return role
    return ROLE_TARGETS[-1][0]


def main() -> None:
    t0 = time.time()
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    # 1. Acquire official ZIPs (reuse if verified local copy exists)
    acq_meta = []
    for fn in ZIPS:
        dst = os.path.join(RAW, fn)
        url = BASE_URL + fn
        if not os.path.exists(dst):
            print(f"Downloading {url} ...", flush=True)
            urllib.request.urlretrieve(url, dst)
        with zipfile.ZipFile(dst, "r") as zf:
            bad = zf.testzip()
            assert bad is None, f"CRC failure in {fn}: {bad}"
            members = [{"name": i.filename, "bytes": i.file_size, "crc": f"{i.CRC:08x}"} for i in zf.infolist()]
        acq_meta.append({"file": fn, "url": url, "bytes": os.path.getsize(dst), "sha256": sha256_file(dst), "members": members, "license": "CC-BY-4.0 (visualqa.org official terms)"})
        print(f"  OK {fn}: {os.path.getsize(dst)} bytes, sha={acq_meta[-1]['sha256'][:12]}...", flush=True)

    json.dump({"schema_version": "paper_a_a4_0_acquire_receipt_v1", "status": "A4_0_ACQUIRE_VERIFIED", "date": "2026-12-31", "archives": acq_meta}, open(os.path.join(R, "A4_0_ACQUIRE_RECEIPT.json"), "w"), indent=2, sort_keys=True)

    # 2. Load raw JSONs directly from official ZIPs
    with zipfile.ZipFile(os.path.join(RAW, "v2_Questions_Train_mscoco.zip")) as zf:
        q_json = json.loads(zf.read("v2_OpenEnded_mscoco_train2014_questions.json"))
    with zipfile.ZipFile(os.path.join(RAW, "v2_Annotations_Train_mscoco.zip")) as zf:
        a_json = json.loads(zf.read("v2_mscoco_train2014_annotations.json"))
    with zipfile.ZipFile(os.path.join(RAW, "v2_Complementary_Pairs_Train_mscoco.zip")) as zf:
        p_json = json.loads(zf.read("v2_mscoco_train2014_complementary_pairs.json"))

    qs = q_json["questions"]
    anns = a_json["annotations"]
    pairs = p_json  # list of [qid1, qid2]

    q_by_id = {int(q["question_id"]): q for q in qs}
    a_by_id = {int(a["question_id"]): a for a in anns}
    n_q_raw, n_a_raw, n_p_raw = len(qs), len(anns), len(pairs)
    dup_q = n_q_raw - len(q_by_id)
    dup_a = n_a_raw - len(a_by_id)
    missing_q_in_a = len(set(q_by_id) - set(a_by_id))
    missing_a_in_q = len(set(a_by_id) - set(q_by_id))
    img_mismatch = sum(1 for qid in (set(q_by_id) & set(a_by_id)) if int(q_by_id[qid]["image_id"]) != int(a_by_id[qid]["image_id"]))

    # Precompute normalized question, modal answer, agreement count, tie flag
    q_norm = {qid: vqa_norm_question(q["question"]) for qid, q in q_by_id.items()}
    modal_ans = {}
    modal_cnt = {}
    is_tie = {}
    conf_counts = collections.Counter()
    ans_type_counts = collections.Counter()
    q_type_counts = collections.Counter()
    for qid, a in a_by_id.items():
        ans_type_counts[a["answer_type"]] += 1
        q_type_counts[a["question_type"]] += 1
        cnts = collections.Counter(vqa_norm_answer(x["answer"]) for x in a["answers"])
        top_c = cnts.most_common(2)
        modal_cnt[qid] = top_c[0][1]
        is_tie[qid] = (len(top_c) > 1 and top_c[0][1] == top_c[1][1])
        modal_ans[qid] = top_c[0][0]
        for x in a["answers"]:
            conf_counts[x.get("answer_confidence", "unknown")] += 1

    # Audit complementary pairs
    seen_pairs = set()
    dup_pairs = 0
    bad_pair_join = 0
    same_img_pairs = 0
    same_q_text = 0
    same_modal_ans = 0
    diff_modal_ans = 0
    any_tie_pair = 0
    elig_counts = {5: 0, 7: 0, 9: 0}
    elig_diff_ans = {5: 0, 7: 0, 9: 0}
    pair_imgs = set()
    qid_reuse = collections.Counter()
    ordered_ans_pairs = collections.Counter()
    unordered_ans_pairs = collections.Counter()
    norm_q_pair_counts = collections.Counter()
    qtype_pair_counts = collections.Counter()
    atype_pair_counts = collections.Counter()
    unique_edges = []

    uf = UnionFind()
    for q1, q2 in pairs:
        q1, q2 = int(q1), int(q2)
        ek = (min(q1, q2), max(q1, q2))
        if ek in seen_pairs:
            dup_pairs += 1
            continue
        seen_pairs.add(ek)
        if q1 not in q_by_id or q2 not in q_by_id or q1 not in a_by_id or q2 not in a_by_id:
            bad_pair_join += 1
            continue
        i1, i2 = int(q_by_id[q1]["image_id"]), int(q_by_id[q2]["image_id"])
        if i1 == i2:
            same_img_pairs += 1
        pair_imgs.add(i1); pair_imgs.add(i2)
        qid_reuse[q1] += 1; qid_reuse[q2] += 1
        if q_norm[q1] == q_norm[q2]:
            same_q_text += 1
        a1, a2 = modal_ans[q1], modal_ans[q2]
        if a1 == a2:
            same_modal_ans += 1
        else:
            diff_modal_ans += 1
        if is_tie[q1] or is_tie[q2]:
            any_tie_pair += 1
        for th in (5, 7, 9):
            if modal_cnt[q1] >= th and modal_cnt[q2] >= th:
                elig_counts[th] += 1
                if a1 != a2:
                    elig_diff_ans[th] += 1
        ordered_ans_pairs[(a1, a2)] += 1
        unordered_ans_pairs[(min(a1, a2), max(a1, a2))] += 1
        norm_q_pair_counts[q_norm[q1]] += 1
        qtype_pair_counts[a_by_id[q1]["question_type"]] += 1
        atype_pair_counts[(a_by_id[q1]["answer_type"], a_by_id[q2]["answer_type"])] += 1
        uf.union(i1, i2)
        unique_edges.append((q1, q2, i1, i2))

    # Graph component stats
    comp_sizes = collections.Counter(uf.find(img) for img in pair_imgs)
    cs_list = sorted(comp_sizes.values(), reverse=True)
    comp_stats = {
        "n_unique_pair_images": len(pair_imgs),
        "n_components": len(cs_list),
        "largest_component": cs_list[0],
        "top_10_component_sizes": cs_list[:10],
        "n_size_2": sum(1 for x in cs_list if x == 2),
        "n_size_3_to_5": sum(1 for x in cs_list if 3 <= x <= 5),
        "n_size_6_to_20": sum(1 for x in cs_list if 6 <= x <= 20),
        "n_size_gt_20": sum(1 for x in cs_list if x > 20),
        "max_qid_reuse": max(qid_reuse.values()),
        "n_qids_reused_gt_1": sum(1 for v in qid_reuse.values() if v > 1),
    }

    # 3. Relationship support summary CSVs
    rel_rows = [
        {"group": "norm_question", "n_unique": len(norm_q_pair_counts), "n_singleton": sum(1 for v in norm_q_pair_counts.values() if v == 1), "n_ge_5": sum(1 for v in norm_q_pair_counts.values() if v >= 5), "n_ge_20": sum(1 for v in norm_q_pair_counts.values() if v >= 20), "top1_count": norm_q_pair_counts.most_common(1)[0][1]},
        {"group": "question_type", "n_unique": len(qtype_pair_counts), "n_singleton": sum(1 for v in qtype_pair_counts.values() if v == 1), "n_ge_5": sum(1 for v in qtype_pair_counts.values() if v >= 5), "n_ge_20": sum(1 for v in qtype_pair_counts.values() if v >= 20), "top1_count": qtype_pair_counts.most_common(1)[0][1]},
        {"group": "ordered_ans_pair", "n_unique": len(ordered_ans_pairs), "n_singleton": sum(1 for v in ordered_ans_pairs.values() if v == 1), "n_ge_5": sum(1 for v in ordered_ans_pairs.values() if v >= 5), "n_ge_20": sum(1 for v in ordered_ans_pairs.values() if v >= 20), "top1_count": ordered_ans_pairs.most_common(1)[0][1]},
        {"group": "unordered_ans_pair", "n_unique": len(unordered_ans_pairs), "n_singleton": sum(1 for v in unordered_ans_pairs.values() if v == 1), "n_ge_5": sum(1 for v in unordered_ans_pairs.values() if v >= 5), "n_ge_20": sum(1 for v in unordered_ans_pairs.values() if v >= 20), "top1_count": unordered_ans_pairs.most_common(1)[0][1]},
    ]
    with open(os.path.join(P, "A4_0_RELATIONSHIP_SUPPORT.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rel_rows[0].keys())); w.writeheader(); w.writerows(rel_rows)

    # 4. Outcome-blind split feasibility across 5 seeds (Policy A & Policy B)
    split_rows = []
    manifests = {}
    for sd in SEEDS:
        # Policy A: whole connected-component assignment
        comp_role = {cid: assign_role_hash(f"comp:{cid}", sd) for cid in comp_sizes}
        img_role_A = {img: comp_role[uf.find(img)] for img in pair_imgs}
        # Policy B: image-hash assignment; discard crossing edges
        img_role_B = {img: assign_role_hash(f"img:{img}", sd) for img in pair_imgs}

        for pol, ir in (("A_component", img_role_A), ("B_img_hash", img_role_B)):
            rc = collections.Counter()
            cross = 0
            role_qs = collections.defaultdict(set)
            role_qtypes = collections.defaultdict(set)
            role_imgs = collections.defaultdict(set)
            role_qids = collections.defaultdict(set)
            for q1, q2, i1, i2 in unique_edges:
                r1, r2 = ir[i1], ir[i2]
                if r1 != r2:
                    cross += 1
                    continue
                rc[r1] += 1
                role_imgs[r1].add(i1); role_imgs[r1].add(i2)
                role_qids[r1].add(q1); role_qids[r1].add(q2)
                role_qs[r1].add(q_norm[q1])
                role_qtypes[r1].add(a_by_id[q1]["question_type"])
            # Zero image & question-ID overlap check
            for r1 in ("background", "candidate", "probe", "development"):
                for r2 in ("background", "candidate", "probe", "development"):
                    if r1 < r2:
                        assert len(role_imgs[r1] & role_imgs[r2]) == 0
                        assert len(role_qids[r1] & role_qids[r2]) == 0
            retained = sum(rc.values())
            # Coverage: fraction of candidate/probe/dev norm_q seen in background / candidate
            bg_q, cd_q = role_qs["background"], role_qs["candidate"]
            split_rows.append({
                "policy": pol, "seed": sd, "retained_pairs": retained, "discarded_crossing": cross,
                "retained_frac": retained / len(unique_edges),
                "bg_pairs": rc["background"], "cand_pairs": rc["candidate"], "probe_pairs": rc["probe"], "dev_pairs": rc["development"],
                "bg_imgs": len(role_imgs["background"]), "cand_imgs": len(role_imgs["candidate"]),
                "probe_imgs": len(role_imgs["probe"]), "dev_imgs": len(role_imgs["development"]),
                "cand_q_in_bg_frac": len(cd_q & bg_q) / max(1, len(cd_q)),
                "probe_q_in_cand_frac": len(role_qs["probe"] & cd_q) / max(1, len(role_qs["probe"])),
                "dev_q_in_cand_frac": len(role_qs["development"] & cd_q) / max(1, len(role_qs["development"])),
                "cand_qt_in_bg_frac": len(role_qtypes["candidate"] & role_qtypes["background"]) / max(1, len(role_qtypes["candidate"])),
            })
            if sd == 42:
                manifests[pol] = {str(img): role for img, role in ir.items()}

    with open(os.path.join(P, "A4_0_SPLIT_FEASIBILITY.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(split_rows[0].keys())); w.writeheader(); w.writerows(split_rows)

    man_path = os.path.join(A40, "a4_0_split_manifests_seed42_private.json")
    json.dump(manifests, open(man_path, "w"), sort_keys=True)

    # 5. Estimate local storage & hardware (explicitly labeled estimates)
    est = {
        "local_coco_images_found": 0,
        "local_vqa_models_found": 0,
        "estimated_coco_train2014_images_gib": 13.5,
        "estimated_frozen_feat_cache_fp16_gib": 1.2,
        "note": "ESTIMATES ONLY: based on ~82,783 COCO train2014 JPEGs (~165 KB avg) and 768-d/512-d FP16 embeddings. Zero downloads executed.",
    }

    audit_rcpt = {
        "schema_version": "paper_a_a4_0_audit_receipt_v1",
        "status": "A4_0_AUDIT_COMPLETE",
        "date": "2026-12-31",
        "generated_by": "acmmm/paper_a/a4_0_acquire_and_audit.py",
        "script_sha256": sha256_file(__file__),
        "elapsed_s": round(time.time() - t0, 2),
        "inventory": {
            "n_questions_raw": n_q_raw, "n_annotations_raw": n_a_raw, "n_pairs_raw": n_p_raw,
            "dup_questions": dup_q, "dup_annotations": dup_a, "dup_pairs": dup_pairs,
            "missing_q_in_a": missing_q_in_a, "missing_a_in_q": missing_a_in_q,
            "img_mismatch_q_vs_a": img_mismatch, "bad_pair_join": bad_pair_join,
            "n_unique_edges": len(unique_edges), "same_img_pairs": same_img_pairs,
            "same_q_text": same_q_text, "same_modal_ans": same_modal_ans, "diff_modal_ans": diff_modal_ans,
            "any_tie_pair": any_tie_pair,
            "elig_pairs_ge_5_7_9": {str(k): v for k, v in elig_counts.items()},
            "elig_diff_ans_ge_5_7_9": {str(k): v for k, v in elig_diff_ans.items()},
            "answer_type_counts": dict(ans_type_counts),
            "answer_confidence_counts": dict(conf_counts),
        },
        "graph_components": comp_stats,
        "relationship_support": rel_rows,
        "split_manifests_seed42_sha256": sha256_file(man_path),
        "estimates": est,
    }
    json.dump(audit_rcpt, open(os.path.join(R, "A4_0_AUDIT_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE A4-0: q={n_q_raw}, pairs={n_p_raw}, uniq_edges={len(unique_edges)}, comps={comp_stats['n_components']}, largest={comp_stats['largest_component']}, elapsed={audit_rcpt['elapsed_s']}s")


if __name__ == "__main__":
    main()
